"""Resume /goal loops that a gateway restart or a failed turn left ``active`` with nothing driving them.

The continuation lives only in the in-memory adapter FIFO, and a failed or interrupted turn skips the goal hook, so an
active goal can sit idle until the user writes again. A scan at startup and every few minutes commits one canonical
continuation prompt to the session authority's FIFO (``admit_route_wake``, as heartbeats and /loop ticks are admitted):
the adapter FIFO is drained only by a running turn, so it never wakes an idle session. Only an admitted kick counts
toward ``MAX_FUTILE_REKICKS``; a route the authority cannot drive pauses its goal with the reason, never silently.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Iterable

from gateway.wake import PERMANENT_REFUSAL_REASONS
from hermes_cli.goals import GoalManager
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger("gateway.run")

STALE_AFTER_SECONDS = 600.0
SCAN_EVERY_SECONDS = 300.0
MAX_FUTILE_REKICKS = 3  # resumes with no turn counted in between: the turn itself keeps failing
PRODUCER = "goal-continuation"  # the identity ``_post_turn_goal_continuation`` admits a local continuation under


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
    refused = runner.__dict__.setdefault("_goal_rekick_refused", {})  # sid -> retryable refusals since last admit

    def scan():
        found = []
        home = getattr(store, "_routing_home", None) or get_hermes_home()
        with _profile_runtime_scope(home):
            def busy(entry):
                if now - kicked.get(entry.session_id, 0.0) < STALE_AFTER_SECONDS:
                    return True  # kicked recently: do not double-kick while that turn is still queued
                source = runner._restored_source(entry)
                adapter = runner._delivery_adapter_for(source)
                if adapter and entry.session_key in getattr(adapter, "_active_sessions", {}):
                    return True
                return _driven_elsewhere(runner, entry.session_id, getattr(source, "chat_id", None))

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
                if prompt:  # counted toward the cap only once admitted
                    found.append((entry, runner._restored_source(entry), prompt, (count, turns)))
        return found

    count = 0
    try:
        for entry, source, prompt, progress in await runner._run_in_executor_with_context(scan):
            if store.peek_session_id(entry.session_key) != entry.session_id:
                continue  # a reset or compression published a new owner during the executor hop
            adapter = runner._delivery_adapter_for(source)
            if not adapter:
                continue
            sid = entry.session_id
            with runner._profile_scope_for_source(source):
                try:
                    admitted, why = await _admit_kick(runner, adapter, source, prompt), "no route to admit to"
                except AuthorityRefusal as exc:
                    admitted, why = False, exc.reason
                    if exc.reason not in PERMANENT_REFUSAL_REASONS:
                        refused[sid] = refused.get(sid, 0) + 1
                        if refused[sid] <= MAX_FUTILE_REKICKS:
                            logger.info("goal re-kick: session %s refused (%s); retrying on the next scan", sid, why)
                            continue
                        why = f"refused {refused[sid]}x: {why}"
                if not admitted:
                    refused.pop(sid, None)
                    futile.pop(sid, None)
                    reason = f"rekick: undriveable ({why})"
                    await runner._run_in_executor_with_context(lambda: GoalManager(sid).pause(reason))
                    logger.warning("goal re-kick: paused goal for session %s: %s", sid, reason)
                    continue
            refused.pop(sid, None)
            futile[sid] = progress
            kicked[sid] = now
            count += 1
            logger.info("goal re-kick: resumed stalled goal for session %s", sid)
    except Exception:
        logger.debug("goal re-kick scan failed; retrying on next poll", exc_info=True)
    return count


async def _admit_kick(runner: Any, adapter: Any, source: Any, prompt: str) -> bool:
    """Start the continuation turn on an idle session. True once committed (the authority FIFO, or the classic
    adapter path without an authority); False when the authority holds no route to drive (no committed human turn
    to borrow provenance from, or no live local session). Raises ``AuthorityRefusal`` on a refusal."""
    from gateway.session_authorities import active_authority
    from gateway.session_automation import admit_route_wake
    if active_authority(runner) is None:
        # Classic lane, as the heartbeat poller's: FIFO alone never wakes an idle session.
        await adapter.handle_message(runner._synthetic_prompt_event(source, prompt))
        return True
    return await admit_route_wake(runner, adapter, source, prompt, PRODUCER)


def _driven_elsewhere(runner: Any, session_id: str, chat_id: Any) -> bool:
    """An authority input is already queued or running for the session, or a local viewer drives its goal."""
    from gateway.session_authorities import active_authority
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_automation import viewer_driven
    authority = active_authority(runner)
    if authority is None:
        return False
    if viewer_driven(authority, chat_id):
        return True  # the classic CLI judges and continues its own goal (keyed as in ``_run_post_turn_hooks``)
    persistence = authority_persistence(authority)
    return bool(persistence and persistence.admissions.list(session_id=authority.logical_owner(session_id)))
