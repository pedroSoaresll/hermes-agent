"""A card alternating host losses with clean exits must still reach the breaker.

Regression for an unbounded requeue loop left by the host-condition change: each owner-attributed
host loss (H) is requeued uncharged, and the clean exit (V) that follows it is a non-host run.
``host_requeue_payload`` read the host streak from the newest ended run only, so after every V the
streak restarted at 0 and the card requeued forever, never reaching ``consecutive_failures``.

One cycle is one H followed by one V, driven through the real dispatcher tick. The card row is
kept across cycles, as the dispatcher keeps a requeued card, so ``consecutive_failures`` carries
over. Each cycle opens a new run and points the surviving card row at it; the card is never re-seeded.
"""

from __future__ import annotations

import json
import time

import psutil
import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_owner_recovery as kor
from tests.hermes_cli.test_kanban_managed_worker_loss import board  # fixture

# The fixed code must block by this cycle (the bound the PR states).
CYCLES = 10


@pytest.fixture
def exit_box(monkeypatch):
    """Stub only the exit-code source, so the V step is a clean exit (rc 0) or a quota exit (rc 75)."""
    box: dict = {"code": None}
    monkeypatch.setattr(kor, "managed_run_exit_code", lambda conn, tid, pid, lock: box["code"])
    return box


def _absent(base: int) -> int:
    pid = base
    while psutil.pid_exists(pid):
        pid += 1
    return pid


def _open_run(board, tid: str, *, lost: bool) -> None:
    """Open a new running claim on the surviving card row (its counters are kept).

    ``lost=True`` books the run as an owner-attributed host loss (a ``worker_lost`` event with a host
    cause). The card row is updated in place, never re-inserted.
    """
    now = int(time.time())
    host = kb._claimer_id().split(":", 1)[0]
    worker_pid = _absent(3_800_000)
    lock = f"{host}:{_absent(3_900_000)}"
    started = now - 120
    run_id = int(board.conn.execute(
        "INSERT INTO task_runs (task_id, profile, status, claim_lock, claim_expires, worker_pid, started_at) "
        "VALUES (?, 'fan', 'running', ?, ?, ?, ?)",
        (tid, lock, now + 900, worker_pid, started)).lastrowid)
    board.conn.execute(
        "UPDATE tasks SET status='running', claim_lock=?, claim_expires=?, worker_pid=?, "
        "worker_started_at=?, last_heartbeat_at=?, current_run_id=?, started_at=? WHERE id=?",
        (lock, now + 900, worker_pid, None, now - 30, run_id, started, tid))
    board.event(tid, run_id, "claimed", {"lock": lock, "expires": now + 900}, started)
    board.event(tid, run_id, "spawned", {"pid": worker_pid}, started)
    if lost:
        board.event(tid, run_id, "worker_lost",
                    {"reason": "managed_worker_failed", "claim_lock": lock, "run_id": run_id,
                     "pid": worker_pid, "bound": False, "cause": "worker_receipt_timeout"},
                    started + 24)
    board.conn.commit()


def _blocked_cycle(board, exit_box, tid: str, clean_rc: int, cycles: int):
    """1-based cycle at which the card is blocked, or None if it never blocks in ``cycles``."""
    _open_run(board, tid, lost=True)
    for cycle in range(1, cycles + 1):
        board.tick()  # H: owner-attributed host loss, booked crashed and requeued
        if board.state(tid)["status"] == "blocked":
            return cycle
        _open_run(board, tid, lost=False)
        exit_box["code"] = clean_rc
        board.tick()  # V: a clean non-host run, closed by the dispatcher
        exit_box["code"] = None
        if board.state(tid)["status"] == "blocked":
            return cycle
        _open_run(board, tid, lost=True)
    return None


def _seed_card(board, tid: str) -> None:
    """One card row for the whole alternation: its ``consecutive_failures`` must survive every cycle."""
    board.conn.execute(
        "INSERT INTO tasks (id, title, assignee, status, created_at, priority) "
        "VALUES (?, ?, 'fan', 'ready', ?, 5)", (tid, tid, int(time.time()) - 86400))
    board.conn.commit()


def test_alternating_host_loss_and_clean_exit_blocks_within_ten_cycles(board, exit_box):
    _seed_card(board, "t_alt")
    blocked_at = _blocked_cycle(board, exit_box, "t_alt", clean_rc=0, cycles=CYCLES)
    assert blocked_at is not None and blocked_at <= CYCLES, (
        f"alternating host loss + clean exit never blocked in {CYCLES} cycles"
    )


def test_alternating_host_loss_and_quota_exit_blocks_within_ten_cycles(board, exit_box):
    _seed_card(board, "t_alt_quota")
    blocked_at = _blocked_cycle(board, exit_box, "t_alt_quota", clean_rc=kb.KANBAN_RATE_LIMIT_EXIT_CODE,
                                cycles=CYCLES)
    assert blocked_at is not None and blocked_at <= CYCLES, (
        f"alternating host loss + quota exit never blocked in {CYCLES} cycles"
    )
