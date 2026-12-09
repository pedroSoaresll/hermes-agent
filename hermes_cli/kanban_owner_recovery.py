"""Fences that keep two attempts of one card from running side by side: canonical admission
checks for the reclaim paths, the claim wait for an ended run whose process still executes, and
spawned pids the board could not record yet."""
import json
import logging
import os
from pathlib import Path
import time
from typing import Optional
import psutil

_log = logging.getLogger(__name__)


def _owner_receipt(conn, task_id):
    """The parsed ``owner_admitted`` receipt of the task's CURRENT run, or None.

    The receipt is the owner's pointer to its own admission ledger. No receipt means the run
    never reached an owner (a plain dispatcher worker): nothing about it is ambiguous.
    """
    marker = conn.execute(
        "SELECT e.payload FROM task_events e JOIN tasks t ON t.current_run_id=e.run_id "
        "WHERE t.id=? AND e.task_id=t.id AND e.kind='owner_admitted' ORDER BY e.id DESC LIMIT 1",
        (task_id,)).fetchone()
    if marker is None:
        return None
    try:
        receipt = json.loads(marker['payload'])
    except (ValueError, TypeError):
        return {}
    return receipt if isinstance(receipt, dict) else {}


def _admission_row(receipt):
    """``(status, outcome)`` from the owner ledger ``receipt`` names, or None when unreadable.

    None is "the owner said nothing we can read" — never "the owner said the attempt ended".
    """
    if not receipt:
        return None
    from persistence.core.errors import STORE_FAILURES
    from persistence_assembly import open_persistence_reader

    try:
        session_id, request_id = receipt['session_id'], receipt['request_id']
        if session_id is None or request_id is None:
            return None  # a NULL identity names no row, while match() drops a None filter
        with open_persistence_reader(Path(receipt['db'])) as owner:
            rows = owner.admissions.match(session_id=session_id, request_id=request_id)
    except (OSError, KeyError, TypeError, ValueError, *STORE_FAILURES):
        return None
    return (rows[0].status, rows[0].outcome) if rows else None


def _has_worker_pid(conn, task_id) -> bool:
    row = conn.execute("SELECT worker_pid FROM tasks WHERE id=?", (task_id,)).fetchone()
    return row is not None and row['worker_pid'] is not None


def owner_reclaim_paused(conn, task_id):
    """Missing/ambiguous owner receipts never authorize another attempt."""
    receipt = _owner_receipt(conn, task_id)
    if receipt is None:
        return False
    try:
        row = _admission_row(receipt)
        if row is not None and row[0] == 'terminal':
            # Interrupted still pauses the generic reclaim paths; owner_attempt_provably_over decides
            # when nothing can still be running it.
            return row[1] == 'interrupted'
        if row is None or row[0] in {'queued', 'unknown'}:
            return True
        if not _has_worker_pid(conn, task_id):
            # Without a submitter pid to extend or signal, release_stale_claims cannot tell a live
            # started admission from a stranded claim; hold until adopted or settled.
            return True
        from hermes_cli.process_identity import worker_birth
        return worker_birth(psutil.Process(receipt['pid'])) != receipt['birth']
    except (OSError, ValueError, KeyError, TypeError, psutil.Error):
        return True


def _latest_run_event(conn, task_id, kind):
    """The newest ``kind`` payload on the task's CURRENT run, or ``{}``.

    A payload that cannot be read is not a payload that says the attempt is over, so
    callers treat ``{}`` as "no evidence" rather than as an absence.
    """
    row = conn.execute(
        "SELECT e.payload FROM task_events e JOIN tasks t ON t.current_run_id=e.run_id "
        "WHERE t.id=? AND e.task_id=t.id AND e.kind=? ORDER BY e.id DESC LIMIT 1",
        (task_id, kind)).fetchone()
    try:
        payload = json.loads(row['payload']) if row else {}
    except (ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _host_local_lock(lock) -> bool:
    """True when ``lock`` was issued by this host — the only pids we can judge."""
    from hermes_cli import kanban_db as kb
    return bool(lock) and str(lock).startswith(kb._host_prefix())


def bound_interpreter_gone(conn, task_id):
    """True when the owner bound an interpreter to the task's current run and it is dead."""
    bound = _latest_run_event(conn, task_id, 'worker_bound')
    if not bound:
        return False
    from hermes_cli.kanban_db_dispatch import _worker_alive
    return not _worker_alive(bound.get('pid'), bound.get('started_at'))


def _owner_process_gone(receipt) -> bool:
    """True when the receipt's own pid is gone, or its number now belongs to another process.

    The identity rule ``owner_reclaim_paused`` already applies: a live pid whose ``birth``
    differs is a recycled number, not the owner. A zombie keeps its birth until reaped but has
    already exited, so liveness goes through the dispatcher's zombie-aware ``_pid_alive``. A live pid we cannot compare (no ``birth``
    recorded) and an unreadable one are never proof of death.
    """
    try:
        pid = int(receipt['pid'])
    except (KeyError, TypeError, ValueError):
        return False
    from hermes_cli import kanban_db as kb
    if not kb._pid_alive(pid):
        return True  # absent, or an exited zombie still waiting to be reaped
    try:
        from hermes_cli.process_identity import worker_birth
        current = worker_birth(psutil.Process(pid))
    except psutil.NoSuchProcess:
        return True
    except psutil.Error:
        return False
    birth = receipt.get('birth')
    return birth is not None and current != birth


def _run_worker_pids(conn, task_row, task_id):
    """Every worker pid recorded for the task's current run, with its spawn fingerprint."""
    recorded = [(task_row['worker_pid'], task_row['worker_started_at'])]
    for kind in ('spawned', 'worker_bound'):
        payload = _latest_run_event(conn, task_id, kind)
        recorded.append((payload.get('pid'), payload.get('started_at')))
    return [(int(pid), fingerprint) for pid, fingerprint in recorded if pid]


def owner_attempt_provably_over(conn, task_id) -> bool:
    """True when an unresolved owner receipt cannot still be executing this attempt.

    ``owner_reclaim_paused`` is about effects: an admission that may still be in flight is
    never repeated. It must not also mean the run keeps its claim forever. A paused run whose
    owner died, or whose owner settled the admission after losing its worker, may never have
    written a ``worker_bound`` event, so ``bound_interpreter_gone`` cannot speak for it. This
    asks the question that matters — can anything still be executing this attempt? — from
    evidence the board already keeps:

      * the run never bound an interpreter (a bound run is the crash sweep's to book);
      * every worker pid recorded for the run (``tasks.worker_pid``, its ``spawned`` and
        ``worker_bound`` events) is dead or recycled;
      * and the owner's own admission is SETTLED (``status='terminal'``) with at least one
        recorded pid, or the host-local claim has EXPIRED with no heartbeat inside
        ``DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS`` and the admission is settled or (pids
        recorded) the owner's process is gone.

    A settled admission outranks the owner's liveness: the owner is usually the long-lived
    gateway, alive by design, and it settles a lost managed worker's admission without
    extending the claim.

    Missing evidence is never proof: no receipt, a live pid whose identity cannot be
    compared, no recorded pid inside the claim's TTL, or an unreadable clock all return False
    and the pause holds.
    """
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_dispatch import _worker_alive
    if _latest_run_event(conn, task_id, 'worker_bound'):
        return False  # a bound run is the crash sweep's to book (bound_interpreter_gone)
    receipt = _owner_receipt(conn, task_id)
    if receipt is None:
        return False  # no receipt: this pause did not come from an owner attempt
    row = conn.execute(
        "SELECT claim_lock, claim_expires, worker_pid, worker_started_at, last_heartbeat_at "
        "FROM tasks WHERE id=?", (task_id,)).fetchone()
    if row is None or not _host_local_lock(row['claim_lock']):
        return False
    pids = _run_worker_pids(conn, row, task_id)
    if any(_worker_alive(pid, fingerprint) for pid, fingerprint in pids):
        return False
    admission = _admission_row(receipt)
    settled = admission is not None and admission[0] == 'terminal'
    if settled and pids:
        return True
    now = int(time.time())
    expires = kb._to_epoch(row['claim_expires'])
    if expires is None or expires >= now:
        return False
    heartbeat = kb._to_epoch(row['last_heartbeat_at'])
    if heartbeat is not None and now - heartbeat <= kb.DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS:
        return False
    # A lapsed claim: a settled admission is proof; an unsettled one needs recorded pids and a dead owner.
    return settled or (bool(pids) and _owner_process_gone(receipt))


def owner_attempt_note(conn, task_id, lost=None) -> str:
    """One clause naming why the owner says the attempt ended, or ``""``.

    The reclaim paths put this in the run error so the board says what happened instead of
    a bare ``stale_lock=``: a managed worker that died (its owner recorded ``worker_lost``,
    passed as ``lost`` when the caller already read it) is a different fault from a worker
    that never started.
    """
    if lost is None:
        lost = _latest_run_event(conn, task_id, 'worker_lost')
    reason = str(lost.get('reason') or '')
    if reason:
        return f"managed worker lost: {reason[:80]}"
    receipt = _owner_receipt(conn, task_id)
    if receipt is None:
        return ""
    admission = _admission_row(receipt)
    if admission is not None and admission[0] == 'terminal':
        return f"owner admission settled {admission[1] or 'terminal'}"
    return ""


def reclaim_error(conn, task_id, claim_lock) -> str:
    """A stale-lock reclaim's run error, naming how the attempt ended when the owner recorded it."""
    note = owner_attempt_note(conn, task_id)
    return f"stale_lock={claim_lock}" + (f" [{note}]" if note else "")


# A worker lost to the HOST (the owner answered its fixed budgets too late under CPU steal) says
# nothing about the card: its run is booked but not charged to the breaker, and the next spawn waits
# 60 s * 2^n (n = the card's consecutive host requeues so far), capped. The streak is bounded: past
# HOST_REQUEUE_LIMIT in a row a card counts again, so a card that always trips the host still gives up.
HOST_REQUEUE_LIMIT = 8
HOST_REQUEUE_BASE_S = 60
HOST_REQUEUE_CAP_S = 1800


def _run_metadata(raw) -> dict:
    try:
        meta = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _host_streak(conn, task_id) -> int:
    """The card's consecutive host requeues, read from its closed runs newest-first.

    A clean exit (protocol violation) or a quota exit (rate limited) between two host losses is a
    neutral run: it neither extends nor ends the streak. Reading only the newest run let an alternating
    host-loss / clean-exit sequence restart the streak at 0 on every cycle, so the card requeued forever.
    Any other closed run ends the streak. The scan is unbounded on purpose: a row cap would let a long
    run of neutral runs reset the streak."""
    rows = conn.execute("SELECT outcome, error, metadata FROM task_runs WHERE task_id=? AND ended_at IS NOT NULL "
                        "ORDER BY ended_at DESC, id DESC", (task_id,)).fetchall()
    for row in rows:
        meta = _run_metadata(row["metadata"])
        streak = meta.get("host_requeue")
        if isinstance(streak, int) and streak > 0:
            return streak
        if (row["outcome"] or "") == "rate_limited" or _is_protocol_violation(row):
            continue
        return 0
    return 0


def _is_protocol_violation(row) -> bool:
    """A run the dispatcher booked as a protocol violation: its ``protocol_violation`` metadata marker.

    The marker is the durable record the dispatcher writes on the clean-exit path. The error text
    is not used: a real crash can quote the phrase, and matching it would skip that crash as neutral.
    """
    marker = _run_metadata(row["metadata"]).get("protocol_violation")
    return (row["outcome"] or "") == "crashed" and bool(marker)


def host_requeue_payload(conn, task_id, lost=None) -> dict:
    """Run metadata for a loss the owner attributes to the HOST, ``{}`` for any other loss.

    A requeue carries ``requeue_backoff_seconds`` (the respawn guard waits it out) and an incremented
    ``host_requeue`` streak. Once the streak is at the limit the loss is charged like any crash, but
    its run still carries ``host_requeue`` (unchanged), so the next one is charged too until a run that
    is not a host loss resets it."""
    from agent.managed_worker import HOST_CONDITION_CAUSES
    lost = _latest_run_event(conn, task_id, "worker_lost") if lost is None else lost
    cause = lost.get("cause")
    if cause not in HOST_CONDITION_CAUSES:
        return {}
    prior = _host_streak(conn, task_id)
    if prior >= HOST_REQUEUE_LIMIT:
        return {"host_requeue": prior, "cause": cause}
    return {"host_requeue": prior + 1, "cause": cause,
            "requeue_backoff_seconds": min(HOST_REQUEUE_BASE_S * 2 ** prior, HOST_REQUEUE_CAP_S)}


def stamp_host_requeue_error(conn, task_id, error) -> None:
    """``last_failure_error`` for a host requeue that never reaches ``_record_task_failure`` (which stamps it)."""
    from hermes_cli import kanban_db as kb
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET last_failure_error = ? WHERE id = ?", (error[:500], task_id))


def mark_host_requeue(conn, task_id, lost, dead) -> None:
    """Fold ``host_requeue_payload`` into ``dead``; it is not charged to the breaker when it requeues."""
    payload = {} if dead.rate_limited or dead.terminal_provider else host_requeue_payload(conn, task_id, lost)
    dead.event_payload.update(payload)
    dead.host_requeue = "requeue_backoff_seconds" in payload


def host_requeue_cooling(latest_run, now) -> bool:
    """True while ``latest_run`` (the card's newest ended run) is a host requeue still inside its backoff."""
    if latest_run is None or latest_run["outcome"] not in ("crashed", "reclaimed"):
        return False
    from hermes_cli import kanban_db as kb
    backoff = _run_metadata(latest_run["metadata"]).get("requeue_backoff_seconds")
    ended = kb._to_epoch(latest_run["ended_at"])
    return isinstance(backoff, int) and ended is not None and now - ended < backoff


def apply_attempt_note(conn, task_id, pid, dead) -> None:
    """Fold the owner's own record of how the attempt ended into ONE dead worker's booking.

    A bound interpreter whose ``worker_result`` says exit 0 after its managed execution was
    lost reads as a protocol violation. The owner's ``worker_lost`` evidence outranks it: the
    turn never finished, so it books as a crash and charges the breaker, and the
    protocol-violation streak (which reads the persisted payload) does not count it.
    """
    lost = _latest_run_event(conn, task_id, "worker_lost")
    note = owner_attempt_note(conn, task_id, lost)
    if not note:
        return
    dead.event_payload["attempt_note"] = note
    if lost:
        dead.event_payload["worker_lost"] = lost
        mark_host_requeue(conn, task_id, lost, dead)
        if dead.protocol_violation:
            from hermes_cli.kanban_db_dispatch import _PROTOCOL_VIOLATION_ERROR
            dead.protocol_violation = False
            dead.event_payload.pop("protocol_violation", None)
            dead.event_payload["exit_kind"] = dead.kind
            dead.event_kind = "crashed"
            # Keep the worker's last output that _classify_dead_worker appended.
            dead.error_text = (f"pid {pid} exited cleanly after its managed worker was lost."
                               + dead.error_text.removeprefix(_PROTOCOL_VIOLATION_ERROR))
    # Before the worker's own output: the stored error is capped, and the output may be long.
    from hermes_cli.kanban_db_dispatch import WORKER_OUTPUT_SEP
    head, sep, output = dead.error_text.partition(WORKER_OUTPUT_SEP)
    dead.error_text = f"{head} [{note}]{sep}{output}"


def owner_reclaim_blocked(conn, task_id, *, crash_sweep=False) -> bool:
    """True when a reclaim path must leave this task alone.

    The pause protects the effects of an attempt that may still be in flight, and stops
    holding the claim as soon as nothing can still be executing it. A run whose bound
    interpreter is dead stays the crash sweep's alone (``crash_sweep=True``), so it is booked
    ``crashed`` and re-queued once rather than ``reclaimed`` by whichever path ticks first. A
    run that never bound one is released by any path once ``owner_attempt_provably_over``:
    the shape that used to be unreclaimable forever, because ``bound_interpreter_gone`` was the
    only override and it needs the ``worker_bound`` event that run never wrote.
    """
    if not owner_reclaim_paused(conn, task_id):
        return False
    if crash_sweep and bound_interpreter_gone(conn, task_id):
        return False
    return not owner_attempt_provably_over(conn, task_id)


def owner_reclaim_blocked_after_kill(conn, task_id, *, signalled: bool) -> bool:
    """The under-lock re-check for a reclaim path, after its termination step.

    When this host just signalled the run's worker (``signalled``), killing it takes its bound
    interpreter down too (``_watch_submitter``) and the owner settles the admission ``unknown``:
    a pause this path caused itself, which would leave a timed-out run for the crash sweep to
    misbook ``crashed``. Only an interpreter still LIVE (one that bound after the first look)
    keeps the claim. Without a local signal (a foreign-host claim) the bound interpreter's pid
    means nothing here, so a "dead" reading is no proof and the plain gate applies.
    """
    return owner_reclaim_blocked(conn, task_id, crash_sweep=signalled)


def managed_run_exit_code(conn, task_id, worker_pid, claim_lock):
    """The exit code a managed run's authority recorded for the task's CURRENT run, else None.

    Managed interpreters are children of the authority, not the dispatcher, so their result is
    read from the run's ``worker_result`` event (it survives a dispatcher restart and cannot be
    reaped here). It speaks for the run only under the same claim and from a pid of this run:
    the dispatcher's own worker, or the owner-side interpreter ``worker_bound`` recorded under
    that claim — ``session_kanban._record_worker_result`` writes the interpreter's pid, never the
    spawned submitter's ``tasks.worker_pid``."""
    def latest(kind):
        row = conn.execute(
            "SELECT e.payload FROM task_events e JOIN tasks t ON t.current_run_id=e.run_id "
            "WHERE t.id=? AND e.task_id=t.id AND e.kind=? ORDER BY e.id DESC LIMIT 1", (task_id, kind)).fetchone()
        try:
            payload = json.loads(row['payload']) if row else {}
        except ValueError:
            return {}
        return payload if isinstance(payload, dict) else {}

    result, bound = latest('worker_result'), latest('worker_bound')
    pids = {worker_pid, *([bound.get('pid')] if bound.get('claim_lock') == claim_lock else [])}
    return result.get('exit_code') if result.get('claim_lock') == claim_lock and result.get('pid') in pids else None


def _executing_pid(conn, task_id, run) -> Optional[int]:
    """The ended ``run``'s spawn pid or bound interpreter pid that is still that same process on
    this host (``_worker_alive``: recorded start-time identity), else None. The caller's own pid
    is skipped: nothing can wait for itself."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_dispatch import _worker_alive
    row = kb._latest_event(conn, task_id, "worker_bound", run_id=run["id"])
    bound = kb._json_dict(row["payload"]) if row else {}
    for pid, fingerprint, lock in (
            (run["worker_pid"], run["worker_started_at"], run["claim_lock"]),
            (bound.get("pid"), bound.get("started_at"), bound.get("claim_lock"))):
        if pid and int(pid) != os.getpid() and _host_local_lock(lock) and _worker_alive(int(pid), fingerprint):
            return int(pid)
    return None


def _ended_run_still_executing(conn, task_id, now) -> Optional[tuple[int, int]]:
    """``(run id, pid)`` of a recently ended run of the card whose process still executes, else
    None. Bounded by one claim TTL after the run ended, so a wedged process, or a reused pid whose
    identity was never recorded, cannot hold the card forever. Read-only."""
    from hermes_cli import kanban_db as kb
    runs = conn.execute(
        "SELECT id, worker_pid, worker_started_at, claim_lock FROM task_runs "
        "WHERE task_id = ? AND ended_at > ? ORDER BY id DESC",
        (task_id, now - kb.DEFAULT_CLAIM_TTL_SECONDS)).fetchall()
    for run in runs:
        pid = _executing_pid(conn, task_id, run)
        if pid is not None:
            return run["id"], pid
    return None


def claim_waits_for_ended_run(conn, task_id, now) -> bool:
    """True while a recently ended run of the card still executes (a worker that blocked, completed
    or requested review keeps running for a while): claiming now would put two workers in one
    workspace. Writes one ``claim_deferred`` event per run and pid. Caller holds the write txn."""
    from hermes_cli import kanban_db as kb
    waiting = _ended_run_still_executing(conn, task_id, now)
    if waiting is None:
        return False
    run_id, pid = waiting
    payload = {"reason": "ended_run_still_executing", "pid": pid}
    last = kb._latest_event(conn, task_id, "claim_deferred", run_id=run_id)
    if last is None or kb._json_dict(last["payload"]) != payload:
        kb._append_event(conn, task_id, "claim_deferred", payload, run_id=run_id)
    return True


def rows_not_waiting(conn, rows) -> list:
    """The ``rows`` (each with an ``id``) whose claim would not wait for an ended run. Read-only."""
    now = int(time.time())
    return [row for row in rows if _ended_run_still_executing(conn, row["id"], now) is None]


def hold_waiting_claims(conn, rows, result, *, dry_run: bool) -> list:
    """One lane's ``rows`` without those whose claim would wait, so none of them reserves or uses a
    spawn slot. Each is listed in ``result.respawn_guarded`` and, outside a dry run, gets its
    ``claim_deferred`` event."""
    from hermes_cli import kanban_db as kb
    free = rows_not_waiting(conn, rows)
    free_ids = {row["id"] for row in free}
    for row in rows:
        if row["id"] in free_ids:
            continue
        result.respawn_guarded.append((row["id"], "claim_deferred"))
        if not dry_run:
            with kb.write_txn(conn):
                claim_waits_for_ended_run(conn, row["id"], int(time.time()))
    return free


# ``(board file, task id, run id) -> (pid, fingerprint, claim lock)`` of children that started while
# the board refused the write. Process-local: a one-shot dispatcher relies on the worker registering
# itself (``adopt_worker_pid``).
_unrecorded_pids: dict = {}


def _board_file(conn) -> str:
    return str(conn.execute("PRAGMA database_list").fetchone()[2])


def publish_worker_pid(conn, task, pid: int) -> None:
    """``_set_worker_pid`` for a child that is already running. A failed write (a locked board) must
    not reach the spawn-failure path, which would release the claim beside that child: the claim is
    kept and the write retried by ``record_unrecorded_worker_pids``. The fingerprint is captured
    now, while the number is certainly the child's."""
    from hermes_cli import kanban_db_dispatch as kbd
    fingerprint = kbd._process_fingerprint(pid) or kbd.UNVERIFIED_WORKER_FINGERPRINT
    try:
        kbd._set_worker_pid(
            conn, task.id, pid, run_id=task.current_run_id, claim_lock=task.claim_lock, started_at=fingerprint)
    except Exception:  # health: allow BLE001 -- any escape here releases the claim beside a live child; logged with traceback
        _log.warning("kanban: pid %s of %s not recorded; keeping its claim and retrying", pid, task.id, exc_info=True)
        _unrecorded_pids[(_board_file(conn), task.id, task.current_run_id)] = (pid, fingerprint, task.claim_lock)


def record_unrecorded_worker_pids(conn) -> None:
    """Retry the pid writes ``publish_worker_pid`` could not make on this board. A run that ended in
    the meantime still gets its pid, so the claim wait and the terminal-worker reap can see it."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_dispatch as kbd
    board_file = _board_file(conn)
    for key in [key for key in _unrecorded_pids if key[0] == board_file]:
        (_, task_id, run_id), (pid, fingerprint, claim_lock) = key, _unrecorded_pids[key]
        try:
            kbd._set_worker_pid(conn, task_id, pid, run_id=run_id, claim_lock=claim_lock, started_at=fingerprint)
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE task_runs SET worker_pid = ?, worker_started_at = ? "
                    "WHERE id = ? AND task_id = ? AND worker_pid IS NULL AND ended_at IS NOT NULL",
                    (pid, fingerprint, run_id, task_id))
        except Exception:  # health: allow BLE001 -- one failed retry must not abort the reclaim phase; logged with traceback
            _log.warning("kanban: pid %s of %s still not recorded", pid, task_id, exc_info=True)
            continue
        del _unrecorded_pids[key]
