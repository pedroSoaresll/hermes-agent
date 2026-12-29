"""Resume /goal loops that a gateway restart or a failed turn left ``active`` with nothing driving them.

The continuation lives only in the in-memory adapter FIFO, and a failed or interrupted turn skips the goal hook, so an
active goal can sit idle until the user writes again. A scan at startup and every few minutes commits one canonical
continuation prompt to the session authority's FIFO (``admit_route_wake``, as heartbeats and /loop ticks are admitted):
the adapter FIFO is drained only by a running turn, so it never wakes an idle session. Only an admitted kick counts
toward the futile count; a route the authority cannot drive pauses its goal with the reason, never silently.
Never while ``hermes pause`` holds the emergency stop (the global one, or the goal's own profile's), never into a
session whose row ended or is gone (a webhook one-shot, a closed CLI session: the turn would run on a new goal-less
session), never a goal idle past ``MAX_IDLE_SECONDS`` (``/goal resume`` restarts that clock). Each session is read and
written in its own profile scope.

A kick whose turn made no progress (``turns_used`` unchanged) is futile; a model-provider outage makes every resumed
turn fail, so after ``MAX_FUTILE_REKICKS`` of them the spacing between kicks doubles (``rekick_backoff``, capped at
``MAX_BACKOFF_SECONDS``) instead of pausing the goal: an outage must never pause a goal for good. Progress resets the
spacing; the 24h ``MAX_IDLE_SECONDS`` retirement is the final bound on retries. A wait barrier that lifted (timer ran out, process finished) parks the goal no longer.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager, nullcontext, suppress
from typing import Any, Callable, Iterable

from gateway.wake import PERMANENT_REFUSAL_REASONS
from hermes_cli.goals import GoalManager
from persistence.core.errors import STORE_FAILURES, AuthorityRefusal

logger = logging.getLogger("gateway.run")

STALE_AFTER_SECONDS = 600.0
SCAN_EVERY_SECONDS = 300.0
MAX_FUTILE_REKICKS = 3  # futile kicks (no turn counted in between) before the backoff starts
MAX_BACKOFF_SECONDS = 3600.0  # the longest spacing between kicks of a goal whose turns keep failing
_MAX_FUTILE_COUNT = MAX_FUTILE_REKICKS + 16  # the stored count stops here: the backoff is capped long before
MAX_IDLE_SECONDS = 86400.0  # older than this a goal is abandoned, not stalled: paused, never revived
PRODUCER = "goal-continuation"  # the identity ``_post_turn_goal_continuation`` admits a local continuation under


def rekick_backoff(count: int) -> float:
    """Seconds a goal with *count* consecutive futile kicks waits before the next one (0.0: the normal spacing)."""
    if count <= MAX_FUTILE_REKICKS:
        return 0.0
    exponent = min(count, _MAX_FUTILE_COUNT) - MAX_FUTILE_REKICKS
    return min(STALE_AFTER_SECONDS * 2 ** exponent, MAX_BACKOFF_SECONDS)


def is_stalled(state: Any, now: float, stale_after: float = STALE_AFTER_SECONDS) -> bool:
    """True for an active, unparked goal whose last activity is older than ``stale_after`` seconds."""
    if state is None or getattr(state, "status", "") != "active":
        return False
    if state.waiting_until or state.waiting_on_pid is not None or state.waiting_on_session is not None:
        return False
    ref = max(state.last_turn_at or 0.0, state.created_at or 0.0)
    return ref > 0 and (now - ref) > stale_after


def unparked_state(session_id: str) -> Any:
    """The goal's state, a satisfied wait barrier cleared first. ``is_waiting`` clears one lazily, but only a turn
    calls it and a parked goal has none coming: left set, the barrier hid the stalled goal from every scan."""
    mgr = GoalManager(session_id)
    if getattr(mgr.state, "status", "") == "active":
        mgr.is_waiting()
    return mgr.state


def rekick_candidates(entries: Iterable[Any], load_state: Callable[[str], Any], now: float,
                      stale_after: float = STALE_AFTER_SECONDS,
                      is_busy: Callable[[Any], bool] = lambda entry: False) -> list[Any]:
    out = []
    for entry in entries:
        if entry.origin is None or not entry.session_id or getattr(entry, "suspended", False):
            continue
        try:
            if not is_busy(entry) and is_stalled(load_state(entry.session_id), now, stale_after):
                out.append(entry)
        except Exception:  # one unreadable session must not end the scan for the others
            logger.warning("goal re-kick: checking session %s failed; retrying on the next scan",
                           entry.session_id, exc_info=True)
    return out


def _note_unserved_profiles(runner: Any, unserved: dict) -> None:
    """One WARNING the first time a scan skips sessions of a profile this gateway does not serve; DEBUG after.
    A profile with no skipped session in a scan is forgotten, so it warns again if it is retired again."""
    warned = runner.__dict__.setdefault("_goal_rekick_unserved_warned", set())
    for profile in list(warned):
        if profile not in unserved:
            warned.discard(profile)
    for profile, sids in unserved.items():
        if profile in warned:
            logger.debug("goal re-kick: %d session(s) still skipped: profile %r is not served", len(sids), profile)
            continue
        warned.add(profile)
        logger.warning("goal re-kick: skipping %d session(s) bound to profile %r, which this gateway does not serve "
                       "(retired or parked); their goals are not read", len(sids), profile)


async def rekick_stalled_goals(runner: Any, *, now: float | None = None) -> int:
    """Enqueue one continuation per stalled goal; returns how many were kicked. Never raises.

    Under ``gateway.multiplex_profiles`` a profile session's goal, authority, admissions and viewer registry live in
    that profile's home: every per-session read and write runs in the session's own profile scope (as the heartbeat
    restore does), never the launch scope, where ``GoalManager(sid)`` sees no goal at all."""
    from agent.estop import check_paused, is_engaged
    from hermes_constants import get_hermes_home

    now = time.time() if now is None else now
    store = runner.session_store
    # Anchor a default-profile origin to the gateway home, never the scope the poller inherited.
    home = getattr(store, "_routing_home", None) or get_hermes_home()
    kicked = runner.__dict__.setdefault("_goal_rekicked", {})
    futile = runner.__dict__.setdefault("_goal_rekick_futile", {})  # sid -> (kicks, turns_used at last kick)
    refused = runner.__dict__.setdefault("_goal_rekick_refused", {})  # sid -> retryable refusals since last admit

    def busy(entry, source):
        spacing = max(STALE_AFTER_SECONDS, rekick_backoff(futile.get(entry.session_id, (0, None))[0]))
        if now - kicked.get(entry.session_id, 0.0) < spacing:
            return True  # kicked recently: no double-kick while that turn is queued, and backed off while turns fail
        adapter = runner._delivery_adapter_for(source)
        if adapter and entry.session_key in getattr(adapter, "_active_sessions", {}):
            return True
        return _driven_elsewhere(runner, entry.session_id, getattr(source, "chat_id", None))

    def scan_group(scope_key, group, found):
        sources = {id(entry): source for entry, source in group}
        # `hermes pause`, read here in the group's own scope (its profile's sentinel, and the global one): no
        # admission, no counting, no goal paused; the next scan after `hermes resume` decides.
        if check_paused(f"goal-rekick:{getattr(scope_key, 'name', '')}", logger):
            return
        for entry in rekick_candidates([entry for entry, _ in group], unparked_state, now,
                                       is_busy=lambda entry: busy(entry, sources[id(entry)])):
            try:
                mgr = GoalManager(entry.session_id)
                retired = _retired_reason(store, entry.session_id, entry.session_key, mgr.state, now)
                if retired:
                    mgr.pause(retired)
                    futile.pop(entry.session_id, None)
                    logger.warning("goal re-kick: paused goal for session %s: %s", entry.session_id, retired)
                    continue
                count, last_turns = futile.get(entry.session_id, (0, None))
                turns = getattr(mgr.state, "turns_used", 0)
                count = min(count + 1, _MAX_FUTILE_COUNT) if turns == last_turns else 1
                if count == MAX_FUTILE_REKICKS + 1 and turns == last_turns:
                    logger.warning("goal re-kick: session %s made no progress after %d resumes; backing off to every "
                                   "%ds", entry.session_id, MAX_FUTILE_REKICKS,
                                   max(STALE_AFTER_SECONDS, rekick_backoff(count)))
                prompt = mgr.next_continuation_prompt()
                if prompt:  # counted only once admitted
                    found.append((entry, sources[id(entry)], prompt, (count, turns)))
            except Exception:
                logger.warning("goal re-kick: scanning session %s failed; retrying on the next scan",
                               entry.session_id, exc_info=True)

    def scan():
        from gateway.profile_routing import ProfileRouteRejected
        from gateway.run import _profile_runtime_scope
        from gateway.run_profile_home import background_profile_refusals
        found = []
        with _profile_runtime_scope(home):  # the gateway home: a default-profile origin resolves to it
            # One scope entry per profile, not per session (an entry hydrates the profile's secret scope).
            by_scope: dict = {}
            unserved: dict = {}  # profile name -> session ids skipped this scan
            for entry in store.list_sessions():
                if entry.origin is None or not entry.session_id or getattr(entry, "suspended", False):
                    continue
                try:
                    with background_profile_refusals():  # the restore re-pins the bot, which resolves the profile
                        source = runner._restored_source(entry)
                        scope = runner._profile_scope_key_for_source(source)
                    by_scope.setdefault(scope, []).append((entry, source))
                except ProfileRouteRejected as exc:
                    unserved.setdefault(exc.profile, []).append(entry.session_id)
                except Exception:
                    logger.warning("goal re-kick: resolving the profile of session %s failed; retrying on the "
                                   "next scan", entry.session_id, exc_info=True)
            _note_unserved_profiles(runner, unserved)
            for scope_key, group in by_scope.items():
                try:
                    with runner._profile_scope_for_source(group[0][1]):
                        scan_group(scope_key, group, found)
                except Exception:
                    logger.warning("goal re-kick: scanning the profile of session %s failed; retrying on the "
                                   "next scan", group[0][0].session_id, exc_info=True)
        return found

    def pause_in_scope(sid, source, reason):
        with _entry_scope(runner, home, source):
            GoalManager(sid).pause(reason)

    async def retry_or_pause(sid, source, why, permanent=False):
        """A refusal or failure that may clear: retried on later scans, the goal paused once it exceeds the cap."""
        if not permanent:
            refused[sid] = refused.get(sid, 0) + 1
            if refused[sid] <= MAX_FUTILE_REKICKS:
                logger.info("goal re-kick: session %s refused (%s); retrying on the next scan", sid, why)
                return
            why = f"refused {refused[sid]}x: {why}"
        refused.pop(sid, None)
        futile.pop(sid, None)
        reason = f"rekick: undriveable ({why})"
        await runner._run_in_executor_with_context(lambda: pause_in_scope(sid, source, reason))
        logger.warning("goal re-kick: paused goal for session %s: %s", sid, reason)

    count = 0
    try:
        for entry, source, prompt, progress in await runner._run_in_executor_with_context(scan):
            sid = entry.session_id
            try:
                if store.peek_session_id(entry.session_key) != sid:
                    continue  # a reset or compression published a new owner during the executor hop
                adapter = runner._delivery_adapter_for(source)
                if not adapter or entry.session_key in getattr(adapter, "_active_sessions", {}):
                    continue  # a turn started during the executor hop: its own goal hook continues the goal
                with _entry_scope(runner, home, source):
                    if is_engaged():
                        continue  # paused since the scan: uncounted, like the scan's own check
                    try:
                        admitted = await _admit_kick(runner, adapter, source, prompt)
                    except AuthorityRefusal as exc:
                        await retry_or_pause(sid, source, exc.reason, exc.reason in PERMANENT_REFUSAL_REASONS)
                        continue
                    if not admitted:  # possibly a transient refusal ``admit_route_wake`` suppressed
                        await retry_or_pause(sid, source, "no route to admit to")
                        continue
            except Exception as exc:  # isolated: the other sessions of this scan still get their kick
                logger.warning("goal re-kick: session %s failed; retrying on the next scan", sid, exc_info=True)
                with suppress(Exception):
                    await retry_or_pause(sid, source, f"error: {type(exc).__name__}")
                continue
            refused.pop(sid, None)
            futile[sid] = progress
            kicked[sid] = now
            count += 1
            logger.info("goal re-kick: resumed stalled goal for session %s", sid)
    except Exception:
        logger.debug("goal re-kick scan failed; retrying on next poll", exc_info=True)
    return count


@contextmanager
def _entry_scope(runner: Any, home: Any, source: Any):
    """*source*'s own profile scope, resolved as the scan resolved it. Under multiplexing a default-profile origin
    resolves against the bound home, so the gateway home is bound first (without its secrets: the inner scope binds
    the session's own); a standalone gateway binds nothing extra."""
    from gateway.run import _profile_runtime_scope
    multiplexed = getattr(getattr(runner, "config", None), "multiplex_profiles", False)
    with (_profile_runtime_scope(home, hydrate_secrets=False) if multiplexed else nullcontext()), \
            runner._profile_scope_for_source(source):
        yield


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


def _retired_reason(store: Any, session_id: str, session_key: str | None, state: Any, now: float) -> str | None:
    """Why the goal must be paused instead of kicked: its session is gone, or it is idle past ``MAX_IDLE_SECONDS``.

    Gone is ``_is_session_ended_in_db``'s verdict, the one routing self-heals on: an ended row, or no row at all (a
    hard delete), whose route the next turn would re-home onto a new goal-less session. A gateway restart mid-turn
    leaves the row open; a read failure is "not gone" (fail open)."""
    if store._is_session_ended_in_db(session_id, session_key=session_key):
        return f"rekick: session ended ({_end_reason(store, session_id)})"
    idle = now - max(state.last_turn_at or 0.0, state.created_at or 0.0)
    if idle > MAX_IDLE_SECONDS:
        return f"rekick: idle {int(idle // 3600)}h, past the {int(MAX_IDLE_SECONDS // 3600)}h revival limit"
    return None


def _end_reason(store: Any, session_id: str) -> str:
    """The ended row's reason, for the pause message only."""
    try:
        persistence = store._persistence_for_session_id(session_id)
        row = persistence.sessions.get(session_id) if persistence is not None else None
    except STORE_FAILURES:
        return "no reason"
    if row is None:
        return "no session row"
    return getattr(row, "end_reason", None) or "no reason"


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
    if not persistence:
        return False
    # A local automation is stored under the receipt id (the chat id), which a rotated transcript no longer equals.
    owners = {authority.logical_owner(session_id), *([str(chat_id)] if chat_id else [])}
    return any(persistence.admissions.list(session_id=owner) for owner in owners)
