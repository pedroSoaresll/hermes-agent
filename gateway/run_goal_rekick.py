"""Resume /goal loops that a gateway restart or a failed turn left ``active`` with nothing driving them.

The continuation lives only in the in-memory adapter FIFO, and a failed or interrupted turn skips the goal hook, so an
active goal can sit idle until the user writes again. A scan at startup and every few minutes re-enqueues one canonical
continuation prompt through the same FIFO path ``_post_turn_goal_continuation`` uses.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Iterable

from hermes_cli.goals import GoalManager

logger = logging.getLogger("gateway.run")

STALE_AFTER_SECONDS = 600.0
SCAN_EVERY_SECONDS = 300.0
MAX_FUTILE_REKICKS = 3  # resumes with no turn counted in between: the turn itself keeps failing


def is_stalled(state: Any, now: float, stale_after: float = STALE_AFTER_SECONDS) -> bool:
    """True for an active, unparked goal whose last activity is older than ``stale_after`` seconds."""
    if state is None or getattr(state, "status", "") != "active":
        return False
    if state.waiting_until or state.waiting_on_pid is not None or state.waiting_on_session is not None:
        return False
    ref = max(state.last_turn_at or 0.0, state.created_at or 0.0)
    return ref > 0 and (now - ref) > stale_after


def rekick_candidates(entries: Iterable[Any], load_state: Callable[[str], Any], now: float,
                      stale_after: float = STALE_AFTER_SECONDS,
                      is_busy: Callable[[Any], bool] = lambda entry: False) -> list[Any]:
    out = []
    for entry in entries:
        if entry.origin is None or not entry.session_id or getattr(entry, "suspended", False):
            continue
        if is_busy(entry):
            continue
        if is_stalled(load_state(entry.session_id), now, stale_after):
            out.append(entry)
    return out


async def rekick_stalled_goals(runner: Any, *, now: float | None = None) -> int:
    """Enqueue one continuation per stalled goal; returns how many were kicked. Never raises."""
    from gateway.run import _profile_runtime_scope
    from hermes_constants import get_hermes_home

    now = time.time() if now is None else now
    store = runner.session_store
    kicked = runner.__dict__.setdefault("_goal_rekicked", {})
    futile = runner.__dict__.setdefault("_goal_rekick_futile", {})  # sid -> (kicks, turns_used at last kick)

    def scan():
        found = []
        home = getattr(store, "_routing_home", None) or get_hermes_home()
        with _profile_runtime_scope(home):
            def busy(entry):
                if now - kicked.get(entry.session_id, 0.0) < STALE_AFTER_SECONDS:
                    return True  # kicked recently: do not double-kick while that turn is still queued
                source = runner._restored_source(entry)
                adapter = runner._delivery_adapter_for(source)
                return bool(adapter and entry.session_key in getattr(adapter, "_active_sessions", {}))

            for entry in rekick_candidates(store.list_sessions(), lambda sid: GoalManager(sid).state, now,
                                           is_busy=busy):
                mgr = GoalManager(entry.session_id)
                count, last_turns = futile.get(entry.session_id, (0, None))
                turns = getattr(mgr.state, "turns_used", 0)
                count = count + 1 if turns == last_turns else 1
                if count > MAX_FUTILE_REKICKS:
                    mgr.pause(f"rekick-cap: {MAX_FUTILE_REKICKS} resumes made no progress")
                    futile.pop(entry.session_id, None)
                    continue
                prompt = mgr.next_continuation_prompt()
                if prompt:
                    futile[entry.session_id] = (count, turns)
                    found.append((entry, runner._restored_source(entry), prompt))
        return found

    count = 0
    try:
        for entry, source, prompt in await runner._run_in_executor_with_context(scan):
            if store.peek_session_id(entry.session_key) != entry.session_id:
                continue  # a reset or compression published a new owner during the executor hop
            adapter = runner._delivery_adapter_for(source)
            if not adapter:
                continue
            runner._enqueue_fifo(entry.session_key, runner._synthetic_prompt_event(source, prompt), adapter)
            kicked[entry.session_id] = now
            count += 1
            logger.info("goal re-kick: resumed stalled goal for session %s", entry.session_id)
    except Exception:
        logger.debug("goal re-kick scan failed; retrying on next poll", exc_info=True)
    return count
