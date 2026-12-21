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
from gateway.run_shutdown import GatewayShutdownMixin
from gateway.shutdown_watchdog import disarm_after_teardown
from tests.gateway.restart_test_helpers import make_restart_runner

GatewayRunner = gateway_run.GatewayRunner


# (phase id, how to inject the fault). Each entry patches one awaited step of the stop; the stop then runs the rest.
PHASES = [
    "drain_gateway_runtime",
    "room_worker",
    "systemd_watchdog",
    "secondary_reconnect",
    "notify_sessions",
    "drain_active_work",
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


def _inject(stack: contextlib.ExitStack, runner, phase: str) -> None:
    """Make exactly one stop phase raise a CancelledError from below when it is reached."""
    if phase == "drain_gateway_runtime":
        stack.enter_context(patch("gateway.run_runtime.drain_gateway_runtime",
                                  AsyncMock(side_effect=asyncio.CancelledError())))
    elif phase == "room_worker":
        runner._stop_hosted_room_worker = AsyncMock(side_effect=asyncio.CancelledError())
    elif phase == "systemd_watchdog":
        runner._stop_systemd_watchdog = AsyncMock(side_effect=asyncio.CancelledError())
    elif phase == "secondary_reconnect":
        runner._cancel_secondary_profile_reconnect_tasks = AsyncMock(side_effect=asyncio.CancelledError())
    elif phase == "notify_sessions":
        runner._notify_active_sessions_of_shutdown = AsyncMock(side_effect=asyncio.CancelledError())
    elif phase == "drain_active_work":
        stack.enter_context(patch.object(GatewayRunner, "_stop_drain_active_work",
                                         AsyncMock(side_effect=asyncio.CancelledError())))
    elif phase == "settle_gateway_runtime":
        stack.enter_context(patch("gateway.run_runtime.settle_gateway_runtime",
                                  AsyncMock(side_effect=asyncio.CancelledError())))
    elif phase == "finalize_agents_and_adapters":
        stack.enter_context(patch.object(GatewayRunner, "_stop_finalize_agents_and_adapters",
                                         AsyncMock(side_effect=asyncio.CancelledError())))
    elif phase == "release_runtime_state":
        stack.enter_context(patch.object(GatewayRunner, "_stop_release_runtime_state",
                                         AsyncMock(side_effect=asyncio.CancelledError())))
    elif phase == "quiesce_and_close_session_dbs":
        stack.enter_context(patch.object(GatewayRunner, "_stop_quiesce_and_close_session_dbs",
                                         MagicMock(side_effect=asyncio.CancelledError())))
    else:  # pragma: no cover - a typo in the parametrize list
        raise AssertionError(f"unknown phase {phase}")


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


def test_interrupted_stop_warning_carries_a_traceback(caplog):
    done = threading.Event()
    with caplog.at_level(logging.WARNING, logger="gateway.shutdown_watchdog"):
        with pytest.raises(asyncio.CancelledError):
            with disarm_after_teardown(done):
                raise asyncio.CancelledError()
    records = [r for r in caplog.records if "Gateway stop interrupted" in r.getMessage()]
    assert records, "the interrupted stop must be logged"
    assert records[0].exc_info is not None, "the interrupted-stop warning must carry the traceback"
    assert not done.is_set(), "an interrupted stop must leave the watchdog armed"
