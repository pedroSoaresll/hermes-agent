"""A re-kicked /goal must run a turn on an IDLE authority session, not sit in the adapter FIFO.

``_enqueue_fifo`` only fills the adapter's pending slot, which a running turn drains when it ends;
an idle session has no running turn, so the continuation never ran while the scan logged "resumed".
Real GatewayRunner, DiscordAdapter and SessionAuthority over SQLite.
"""

import time

import pytest

from tests.gateway.test_wake_during_restart_drain_authority import admissions, authority_route, start_human_turn
from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_rekick_admits_a_turn_on_an_idle_authority_session(monkeypatch):
    from gateway.run_goal_rekick import rekick_stalled_goals
    from hermes_cli.goals import GoalManager

    executed = []
    runner, adapter, authority, source = await authority_route(monkeypatch, executed)
    await start_human_turn(runner, adapter, authority, source, None)
    await async_wait_until(lambda: not adapter._active_sessions, what="the adapter slot to release")
    sid = runner.session_store.peek_session_id(runner.session_store._generate_session_key(source))
    GoalManager(sid).set("ship the report")

    assert await rekick_stalled_goals(runner, now=time.time() + 3600) == 1
    await async_wait_until(lambda: len(executed) == 2, what="the re-kicked continuation turn")
    assert executed[1].startswith("[Continuing toward your standing goal]")
    await async_wait_until(
        lambda: admissions(runner, authority, source) == [("messaging", "terminal"), ("automation", "terminal")],
        what="the continuation admission to settle",
    )
