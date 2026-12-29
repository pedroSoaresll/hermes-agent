"""OPS-80: a cancellation raised from below (not by cancelling the stop task) must not abort a restart stop.

On 2026-12-09 the Slack adapter closed its connection while a restart stop was running. A send cancelled from below
raised CancelledError inside the stop, which ended the stop 68 ms after it began. The watchdog then forced the exit.
These tests inject that CancelledError into each teardown phase in turn and expect the stop to finish anyway, with the
resume_pending mark written first, the notices bounded, the reconcile held back during a stop, and the interrupted
stop logged with its traceback.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import gateway.run as gateway_run
from gateway import run_shutdown
from gateway.config import Platform
from gateway.run_shutdown import GatewayShutdownMixin
from tests.gateway.restart_test_helpers import RestartTestAdapter, make_restart_runner

GatewayRunner = gateway_run.GatewayRunner


# (phase id, how to inject the fault). Each entry patches one awaited step of the stop; the stop then runs the rest.
PHASES = [
    "pre_teardown_mark",
    "drain_gateway_runtime",
    "room_worker",
    "systemd_watchdog",
    "secondary_reconnect",
    "notify_sessions",
    "drain_active_work",
    "interrupt_remaining_work",
    "settle_gateway_runtime",
    "finalize_agents_and_adapters",
    "release_runtime_state",
    "quiesce_and_close_session_dbs",
]


@contextlib.contextmanager
def _stop_env(runner, persist: AsyncMock):
    """The fixed patches the existing stop tests use, plus the persist phase as the last-reached marker."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch("gateway.status.remove_pid_file"))
        stack.enter_context(patch("gateway.status.publish_runtime_status"))
        stack.enter_context(patch("agent.auxiliary_client.shutdown_cached_clients"))
        stack.enter_context(patch.object(GatewayRunner, "_stop_persist_exit_state", persist))
        yield stack


def _fault_pre_teardown_mark(stack: contextlib.ExitStack, runner) -> None:
    # Only the first mark (the pre-teardown one, before any notice) raises; the pre-drain mark runs for real.
    real_mark = GatewayRunner._mark_running_sessions_resume_pending

    async def mark_raises_before_teardown(self_, log_prefix):
        if log_prefix.startswith("pre-teardown"):
            raise asyncio.CancelledError()
        return await real_mark(self_, log_prefix)

    stack.enter_context(patch.object(GatewayRunner, "_mark_running_sessions_resume_pending",
                                     mark_raises_before_teardown))


def _fault_drain_gateway_runtime(stack: contextlib.ExitStack, runner) -> None:
    stack.enter_context(patch("gateway.run_runtime.drain_gateway_runtime",
                              AsyncMock(side_effect=asyncio.CancelledError())))


def _fault_room_worker(stack: contextlib.ExitStack, runner) -> None:
    runner._stop_hosted_room_worker = AsyncMock(side_effect=asyncio.CancelledError())


def _fault_systemd_watchdog(stack: contextlib.ExitStack, runner) -> None:
    runner._stop_systemd_watchdog = AsyncMock(side_effect=asyncio.CancelledError())


def _fault_secondary_reconnect(stack: contextlib.ExitStack, runner) -> None:
    runner._cancel_secondary_profile_reconnect_tasks = AsyncMock(side_effect=asyncio.CancelledError())


def _fault_notify_sessions(stack: contextlib.ExitStack, runner) -> None:
    runner._notify_active_sessions_of_shutdown = AsyncMock(side_effect=asyncio.CancelledError())


def _fault_drain_active_work(stack: contextlib.ExitStack, runner) -> None:
    stack.enter_context(patch.object(GatewayRunner, "_stop_drain_active_work",
                                     AsyncMock(side_effect=asyncio.CancelledError())))


def _fault_interrupt_remaining_work(stack: contextlib.ExitStack, runner) -> None:
    # The step runs only when the drain timed out, so force that path and fault the step itself.
    runner._drain_active_agents = AsyncMock(return_value=({}, True))
    stack.enter_context(patch.object(GatewayRunner, "_stop_interrupt_remaining_work",
                                     AsyncMock(side_effect=asyncio.CancelledError())))


def _fault_settle_gateway_runtime(stack: contextlib.ExitStack, runner) -> None:
    stack.enter_context(patch("gateway.run_runtime.settle_gateway_runtime",
                              AsyncMock(side_effect=asyncio.CancelledError())))


def _fault_finalize_agents_and_adapters(stack: contextlib.ExitStack, runner) -> None:
    stack.enter_context(patch.object(GatewayRunner, "_stop_finalize_agents_and_adapters",
                                     AsyncMock(side_effect=asyncio.CancelledError())))


def _fault_release_runtime_state(stack: contextlib.ExitStack, runner) -> None:
    # Raised inside the method body, after the background-task cancel and before the shutdown event is set
    # (run_shutdown.py _stop_release_runtime_state). Patching the whole method would skip the event for any fix.
    stack.enter_context(patch("gateway.run_watchers.drain_pending_cache_releases",
                              MagicMock(side_effect=asyncio.CancelledError())))


def _fault_quiesce_and_close_session_dbs(stack: contextlib.ExitStack, runner) -> None:
    stack.enter_context(patch.object(GatewayRunner, "_stop_quiesce_and_close_session_dbs",
                                     MagicMock(side_effect=asyncio.CancelledError())))


_FAULTS = {
    "pre_teardown_mark": _fault_pre_teardown_mark,
    "drain_gateway_runtime": _fault_drain_gateway_runtime,
    "room_worker": _fault_room_worker,
    "systemd_watchdog": _fault_systemd_watchdog,
    "secondary_reconnect": _fault_secondary_reconnect,
    "notify_sessions": _fault_notify_sessions,
    "drain_active_work": _fault_drain_active_work,
    "interrupt_remaining_work": _fault_interrupt_remaining_work,
    "settle_gateway_runtime": _fault_settle_gateway_runtime,
    "finalize_agents_and_adapters": _fault_finalize_agents_and_adapters,
    "release_runtime_state": _fault_release_runtime_state,
    "quiesce_and_close_session_dbs": _fault_quiesce_and_close_session_dbs,
}


def _inject(stack: contextlib.ExitStack, runner, phase: str) -> None:
    """Make exactly one stop phase raise a CancelledError from below when it is reached."""
    if phase not in _FAULTS:  # pragma: no cover - a typo in the parametrize list
        raise AssertionError(f"unknown phase {phase}")
    _FAULTS[phase](stack, runner)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", PHASES)
async def test_a_cancel_from_below_in_any_stop_phase_still_completes_the_stop(phase):
    runner, _adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.0
    persist = AsyncMock()
    with _stop_env(runner, persist) as stack:
        _inject(stack, runner, phase)
        try:
            await runner.stop()
        except asyncio.CancelledError:
            pytest.fail(f"a cancel from below in the {phase} phase aborted the stop")
    assert persist.await_count == 1, f"the stop never reached persist after a cancel in {phase}"
    assert runner._shutdown_event.is_set() is True


@pytest.mark.asyncio
async def test_pre_drain_resume_pending_mark_is_written_before_the_first_notice():
    runner, _adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.0
    order: list[str] = []

    async def mark(self_, log_prefix):
        order.append("mark")
        return []

    async def notify():
        order.append("notify")

    runner._notify_active_sessions_of_shutdown = notify
    persist = AsyncMock()
    with _stop_env(runner, persist), patch.object(GatewayRunner, "_mark_running_sessions_resume_pending", mark):
        await runner.stop()

    assert "mark" in order and "notify" in order, order
    assert order.index("mark") < order.index("notify"), (
        "the resume_pending mark must be durable before any step that can fail: " + repr(order)
    )


@pytest.mark.asyncio
async def test_hung_notice_send_is_bounded(monkeypatch):
    monkeypatch.setattr(run_shutdown, "_NOTICE_SEND_TIMEOUT_S", 0.05, raising=True)

    class Hung:
        async def send(self, *_args, **_kwargs):
            await asyncio.Event().wait()

    fmt = "Failed to send shutdown notification to %s:%s: %s"
    result = await asyncio.wait_for(
        GatewayShutdownMixin._send_notice_logged(Hung(), "chat", "bye", "slack", fmt), timeout=2
    )
    assert result is False


@pytest.mark.asyncio
async def test_platform_reconcile_is_held_while_a_stop_is_under_way():
    from gateway.run_platform_reconcile import PlatformReconcileHeld

    runner, _adapter = make_restart_runner()
    runner._stop_task = MagicMock()  # stop() sets this when a stop begins
    housekeeping = AsyncMock(side_effect=AssertionError("the reconcile planned while the stop was under way"))
    runner._run_housekeeping_in_executor = housekeeping

    with pytest.raises(PlatformReconcileHeld):
        await runner._apply_primary_platform_plan("watcher")
    housekeeping.assert_not_awaited()


@pytest.mark.asyncio
async def test_platform_reconcile_is_not_held_for_a_restart_that_is_still_waiting_for_idle():
    runner, _adapter = make_restart_runner()
    runner._restart_requested = True  # a restart waiting for idle: the gateway is still serving
    housekeeping = AsyncMock(side_effect=RuntimeError("reached housekeeping"))
    runner._run_housekeeping_in_executor = housekeeping

    with pytest.raises(RuntimeError, match="reached housekeeping"):
        await runner._apply_primary_platform_plan("watcher")
    housekeeping.assert_awaited()


@pytest.mark.asyncio
async def test_a_cancel_from_below_while_marking_one_session_still_marks_the_others_and_completes():
    runner, _adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.0
    marked: list[str] = []

    async def mark(session_key, reason):
        if session_key == "first":
            raise asyncio.CancelledError()
        marked.append(session_key)

    runner._async_session_store = MagicMock()
    runner.async_session_store.mark_resume_pending = mark
    agents = {"first": MagicMock(), "second": MagicMock()}
    runner._running_agents = agents
    for agent in agents.values():
        agent.interrupt.side_effect = lambda *a, **k: runner._running_agents.clear()
    persist = AsyncMock()
    with _stop_env(runner, persist):
        try:
            await runner.stop()
        except asyncio.CancelledError:
            pytest.fail("a cancel from below while marking one session aborted the stop")

    assert "second" in marked, "the other session was left unmarked"
    assert persist.await_count == 1


@pytest.mark.asyncio
async def test_a_held_reconcile_answers_not_applied_and_leaves_the_signature_alone():
    runner, _adapter = make_restart_runner()
    runner._stop_task = MagicMock()
    runner._primary_config_is_file_backed = MagicMock(return_value=True)
    runner._primary_platform_states = MagicMock(return_value={})
    runner._platform_change_ledger = MagicMock()
    runner._primary_platform_signature = ("before",)

    receipt = await runner._reconcile_primary_locked("default", ("after",), "watcher")

    assert receipt["applied"] is False
    assert receipt["reason"] == "stop_under_way"
    assert runner._primary_platform_signature == ("before",)


@pytest.mark.asyncio
async def test_interrupted_stop_warning_carries_a_traceback(caplog):
    """The stop task itself is cancelled while it is inside one phase: the warning must say which phase."""
    entered = asyncio.Event()

    async def hang_in_finalize(_self, _ctx):
        entered.set()
        await asyncio.Event().wait()

    runner, _adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.0
    with _stop_env(runner, AsyncMock()), \
            patch.object(GatewayRunner, "_stop_finalize_agents_and_adapters", hang_in_finalize), \
            caplog.at_level(logging.WARNING, logger="gateway.shutdown_watchdog"):
        stop = asyncio.ensure_future(runner.stop())
        await entered.wait()
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop
    records = [r for r in caplog.records if "Gateway stop interrupted" in r.getMessage()]
    assert records, "the interrupted stop must be logged"
    assert records[0].exc_info is not None, "the interrupted-stop warning must carry the traceback"
    assert "finalize_agents_and_adapters" in records[0].getMessage(), (
        "the interrupted-stop warning must name the phase: " + records[0].getMessage()
    )
    assert not runner._shutdown_watchdog_done.is_set(), "an interrupted stop must leave the watchdog armed"


def _adapter_fault_agent_finalize(runner, first) -> None:
    runner._finalize_shutdown_agents = AsyncMock(side_effect=asyncio.CancelledError())


def _adapter_fault_detached_launch(runner, first) -> None:
    runner._launch_detached_restart_command = AsyncMock(side_effect=asyncio.CancelledError())


def _adapter_fault_idle_cache_cleanup(runner, first) -> None:
    runner._agent_cache = {"idle-session": (MagicMock(), "sig")}
    runner._agent_cache_lock = threading.Lock()
    runner._cleanup_agent_resources_off_loop = AsyncMock(side_effect=asyncio.CancelledError())


def _adapter_fault_completion_batches(runner, first) -> None:
    runner._cancel_process_completion_batch_tasks = AsyncMock(side_effect=asyncio.CancelledError())


def _adapter_fault_adapter_disconnect(runner, first) -> None:
    # The first adapter's disconnect is cancelled; the second adapter must still be reached.
    first.disconnect = AsyncMock(side_effect=asyncio.CancelledError())


_ADAPTER_FAULTS = {
    "agent_finalize": _adapter_fault_agent_finalize,
    "detached_launch": _adapter_fault_detached_launch,
    "idle_cache_cleanup": _adapter_fault_idle_cache_cleanup,
    "completion_batches": _adapter_fault_completion_batches,
    "adapter_disconnect": _adapter_fault_adapter_disconnect,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", [
    "agent_finalize",
    "detached_launch",
    "idle_cache_cleanup",
    "completion_batches",
    "adapter_disconnect",
])
async def test_adapter_disconnect_is_reached_after_a_cancel_from_below(phase):
    """Each awaited step of the adapter teardown is cancelled from below in turn; every adapter must still disconnect."""
    runner, first = make_restart_runner()
    runner._restart_drain_timeout = 0.0
    second = RestartTestAdapter()
    runner.adapters[Platform.SLACK] = second
    first.disconnect = AsyncMock(return_value=None)
    second.disconnect = AsyncMock(return_value=None)
    stop_kwargs = {"restart": True, "detached_restart": True} if phase == "detached_launch" else {}

    _ADAPTER_FAULTS[phase](runner, first)

    persist = AsyncMock()
    with _stop_env(runner, persist):
        try:
            await runner.stop(**stop_kwargs)
        except asyncio.CancelledError:
            pytest.fail(f"a cancel from below in the {phase} step aborted the stop")
    assert persist.await_count == 1, f"the stop never reached persist after a cancel in {phase}"
    assert second.disconnect.await_count == 1, (
        f"the second adapter was not disconnected after a cancel from below in the {phase} step"
    )


@pytest.mark.asyncio
async def test_a_stop_that_begins_during_the_reconcile_housekeeping_lifts_no_adapter():
    from types import SimpleNamespace

    from gateway.run_platform_reconcile import PlatformReconcileHeld

    runner, _adapter = make_restart_runner()  # the Telegram adapter is live
    # An earlier attempt built Telegram; the config no longer wants it, so the plan stops it.
    runner._primary_build_prints = {Platform.TELEGRAM: MagicMock()}
    retire = AsyncMock()
    hot_start = AsyncMock()
    runner._retire_primary_platform = retire
    runner._hot_start_primary_platforms = hot_start

    async def housekeeping_while_a_stop_begins(_load):
        runner._stop_task = MagicMock()  # the stop begins while the reconcile waits in the executor
        return SimpleNamespace(platforms={}), {}, set(), [], None

    runner._run_housekeeping_in_executor = housekeeping_while_a_stop_begins
    try:
        await runner._apply_primary_platform_plan("watcher")
    except PlatformReconcileHeld:
        pass

    retire.assert_not_awaited()
    hot_start.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_swallowed_notice_cancel_is_logged_as_a_warning_with_a_traceback(caplog):
    class SendCancelledFromBelow:
        async def send(self, *_args, **_kwargs):
            raise asyncio.CancelledError()

    fmt = "Failed to send shutdown notification to %s:%s: %s"
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        result = await GatewayShutdownMixin._send_notice_logged(
            SendCancelledFromBelow(), "chat", "bye", "slack", fmt
        )
    assert result is False
    run_records = [r for r in caplog.records if r.name == "gateway.run"]
    warnings = [r for r in run_records if r.levelno >= logging.WARNING]
    assert warnings, (
        "a notice cancelled from below must be logged at WARNING, not debug: "
        + repr([(r.levelname, r.getMessage()) for r in run_records])
    )
    assert warnings[0].exc_info is not None, "the swallowed notice cancel must carry its traceback"


@pytest.mark.asyncio
async def test_a_swallowed_cancel_is_distinguishable_from_a_normal_completion():
    from gateway.run_shutdown import _survive_cancel_from_below

    async def phase_completes():
        return None

    async def phase_cancelled_from_below():
        raise asyncio.CancelledError()

    normal = await _survive_cancel_from_below("probe", phase_completes())
    swallowed = await _survive_cancel_from_below("probe", phase_cancelled_from_below())
    assert swallowed != normal, (
        "a phase cut short by a swallowed cancel returns the same value as one that completed, "
        f"so a caller cannot tell them apart: normal={normal!r} swallowed={swallowed!r}"
    )


@pytest.mark.asyncio
async def test_the_room_worker_check_does_not_log_still_settling_after_a_swallowed_cancel(caplog):
    runner, _adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.0
    runner._stop_hosted_room_worker = AsyncMock(side_effect=asyncio.CancelledError())
    with caplog.at_level(logging.WARNING, logger="gateway.run"), _stop_env(runner, AsyncMock()):
        await runner.stop()
    settling = [r.getMessage() for r in caplog.records if "still settling" in r.getMessage()]
    assert not settling, (
        "a room worker cut short by a cancel from below was reported as still settling: " + repr(settling)
    )
