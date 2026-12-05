"""The stalled-goal re-kick on a LOCAL route, against the real SessionAuthority over SQLite.

A goal a gateway restart left active (its row not ended) is admitted as a local automation and runs a
turn; one idle past the 24h revival limit, or whose session was closed, is paused instead.
"""

import time

import pytest

from tests.waiting import async_wait_until


async def _local_session(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    ran = []

    async def answer(event):
        ran.append(event.text)
        return "ok"

    monkeypatch.setattr(runner, "_handle_message", answer)
    viewer = SessionActor("test-owner", "default", frozenset({"session:create", "session:submit"}), "viewer")
    ref = create_local_session(authority, viewer, dict(request_id="cli", source="cli", model="fixture", toolsets=[]))
    live = authority.sessions[ref.session_id]
    entry = runner.session_store.lookup_by_session_key(live.route)
    return runner, entry, ran


@pytest.mark.asyncio
async def test_rekick_resumes_a_restart_orphaned_local_goal(tmp_path, monkeypatch):
    from gateway.run_goal_rekick import rekick_stalled_goals
    from hermes_cli.goals import GoalManager

    runner, entry, ran = await _local_session(tmp_path, monkeypatch)
    try:
        assert entry is not None and entry.origin is not None
        GoalManager(entry.session_id).set("ship the report")
        assert await rekick_stalled_goals(runner, now=time.time() + 3600) == 1
        await async_wait_until(lambda: ran, timeout=10, what="the re-kicked continuation turn")
        assert ran[0].startswith("[Continuing toward your standing goal]")
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_rekick_pauses_a_local_goal_idle_past_a_day(tmp_path, monkeypatch):
    from gateway.run_goal_rekick import rekick_stalled_goals
    from hermes_cli.goals import GoalManager

    runner, entry, ran = await _local_session(tmp_path, monkeypatch)
    try:
        GoalManager(entry.session_id).set("ship the report")
        assert await rekick_stalled_goals(runner, now=time.time() + 25 * 3600) == 0
        state = GoalManager(entry.session_id).state
        assert state.status == "paused" and ran == []
    finally:
        runner.session_store.close_all_db_handles()
