"""Default routing for kanban cards: the ``kanban.default_assignee`` fill-in for unassigned ready
cards during a dispatch tick, and the reviewer a review handoff goes to (``kanban.default_reviewer``)
so an implementer is never spawned to review its own work.

Split out of ``hermes_cli.kanban_db_dispatch`` and ``hermes_cli.kanban_db``; origin-resident helpers
are reached late-bound via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult

# The origin module's logger, so existing kanban log filters keep matching.
_log = logging.getLogger("hermes_cli.kanban_db")


def apply_default_assignee(
    conn: sqlite3.Connection, task_id: str, assignee: str, *, dry_run: bool,
) -> bool:
    """Persist ``kanban.default_assignee`` on an unassigned ready row.

    Mutating the row keeps board state honest: the task is legitimately owned
    by the default, not "unassigned but secretly routed". ``dry_run`` reports
    without writing. Returns False when the write failed or a concurrent
    assign won the row.
    """
    if dry_run:
        return True
    try:
        with _kb.write_txn(conn):
            updated = conn.execute(
                "UPDATE tasks SET assignee = ? WHERE id = ? "
                "AND (assignee IS NULL OR assignee = '')",
                (assignee, task_id),
            )
            if updated.rowcount != 1:
                # The card was assigned after the tick's read; do not log a phantom assignment.
                return False
            _kb._append_event(
                conn, task_id, "assigned",
                {"assignee": assignee, "source": "kanban.default_assignee"},
            )
    except Exception:  # health: allow BLE001 -- per-card tick boundary moved from kanban_db_dispatch; logs exc_info
        _log.debug(
            "kanban dispatch: failed to apply default_assignee=%r to task %s",
            assignee, task_id, exc_info=True,
        )
        return False
    return True


def fill_default_assignee(
    conn: sqlite3.Connection, task_id: str, default_assignee: Optional[str],
    result: DispatchResult, *, dry_run: bool,
) -> Optional[str]:
    """Assignee to dispatch an unassigned ready card as, or None to skip it this tick.

    Honours ``kanban.default_assignee`` so an unassigned task doesn't park in
    'ready' forever. A card a concurrent assign claimed first is deferred to the
    next tick (which gates its real assignee), not bucketed as unassigned.
    """
    if not default_assignee:
        result.skipped_unassigned.append(task_id)
        return None
    if not apply_default_assignee(conn, task_id, default_assignee, dry_run=dry_run):
        current = conn.execute("SELECT assignee FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if current is None or not current["assignee"]:
            result.skipped_unassigned.append(task_id)
        return None
    result.auto_assigned_default.append(task_id)
    return default_assignee


def default_reviewer(author: Optional[str]) -> Optional[str]:
    """``kanban.default_reviewer``, else an installed ``reviewer`` profile, whichever first is a real
    profile other than ``author``; ``None`` when neither is (the handoff keeps its routing)."""
    from hermes_cli.config import load_config
    from hermes_cli.profiles import normalize_profile_name, profile_exists

    try:
        configured = ((load_config() or {}).get("kanban") or {}).get("default_reviewer")
    except Exception:  # health: allow BLE001 -- an unreadable config must not fail a review handoff; falls back to the reviewer profile
        configured = None
    for name in (configured, "reviewer"):
        if isinstance(name, str) and name.strip():
            canon = normalize_profile_name(name.strip())
            if canon != author and profile_exists(canon):
                return canon
    return None


def review_route(conn: sqlite3.Connection, task_id: str, trow, reviewer: Optional[str]):
    """``(reviewer, implementer, redirected_from)`` for :func:`kanban_db.request_review`; ``None``
    when a re-review has no durable reviewer provenance. The implementer is the run that did the
    work; on a never-claimed card the assignee, unless that is the reviewer itself (``kanban create
    --assignee <reviewer>`` then ``request-review``): request_changes() routes on this field and
    refuses an empty one. A reviewer that is the author (none given, or a named or prior one equal
    to it) goes to :func:`default_reviewer`; with none the handoff keeps that routing."""
    run = conn.execute("SELECT profile FROM task_runs WHERE id = ?", (trow["current_run_id"],)).fetchone()
    run_profile = run["profile"] if run else None
    author = _kb._canonical_assignee(run_profile if reviewer is not None else (run_profile or trow["assignee"]))
    if reviewer is None:
        reviewer = _prior_reviewer(conn, task_id)
        if reviewer is False:
            return None
    reviewer, redirected_from = _kb._canonical_assignee(reviewer), None
    if reviewer is None or reviewer == author:
        fallback = default_reviewer(author)
        if fallback is not None:
            reviewer, redirected_from = fallback, reviewer
    implementer = run_profile
    if implementer is None and trow["assignee"] != reviewer:
        implementer = trow["assignee"]
    return reviewer, implementer, redirected_from


def _prior_reviewer(conn: sqlite3.Connection, task_id: str):
    """Reviewer recorded by the latest ``changes_requested`` run's event.
    ``None`` = first review (no such run); ``False`` = a run exists but its
    provenance is missing/malformed."""
    changes_run = conn.execute(
        "SELECT id FROM task_runs "
        "WHERE task_id = ? AND outcome = 'changes_requested' "
        "ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()
    if changes_run is None:
        return None
    changes_event = _kb._latest_event(conn, task_id, "changes_requested", changes_run["id"])
    reviewer = _kb._json_dict(_kb._row_get(changes_event, "payload")).get("reviewer")
    return reviewer if isinstance(reviewer, str) and reviewer.strip() else False


# Late-bound origin namespace (see module docstring).
from hermes_cli import kanban_db as _kb
