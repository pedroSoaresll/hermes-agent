"""The stalled-goal re-kick under ``gateway.multiplex_profiles``: every per-session read and write in its profile.

A profile session's goal, admissions and viewer registry live in that profile's home. Scanned under the launch
scope, ``GoalManager(sid)`` reads the launch home's ``state_meta`` and sees no goal at all, so a profile's stalled
goal was never resumed and never paused. Real SessionStore, real per-profile stores, two served profiles.
"""
import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner, _profile_runtime_scope
from gateway.session import SessionSource, SessionStore
from hermes_cli import goals
from hermes_cli.goals import GoalManager
from persistence_assembly import open_persistence, profile_scope


@pytest.mark.asyncio
async def test_rekick_reads_and_writes_each_goal_in_its_own_profile(tmp_path, monkeypatch):
    from gateway import run_goal_rekick
    from hermes_constants import get_hermes_home

    home = tmp_path / '.hermes'
    named = home / 'profiles' / 'work'
    named.mkdir(parents=True)
    (named / 'config.yaml').write_text('{}')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(home))
    dbs = {str(p): open_persistence(profile_scope(home=p)) for p in (home, named)}
    monkeypatch.setattr(goals, '_DB_CACHE', dbs)
    config = GatewayConfig(multiplex_profiles=True)
    store = SessionStore(home / 'sessions', config)
    now = time.time() + 3600
    sids = {}
    try:
        # (profile, topic, seconds since the goal's last activity)
        for profile, topic, age in [(None, '11', 0), ('work', '22', 0), ('work', '33', 25 * 3600), (None, '44', 0)]:
            source = SessionSource(platform=Platform.TELEGRAM, chat_id='chat',
                                   thread_id=topic, profile=profile, scope_id='workspace')
            profile_home = named if profile else home
            with _profile_runtime_scope(profile_home):
                entry = store.get_or_create_session(source)  # creates the session row
                mgr = GoalManager(entry.session_id)
                mgr.set('ship ' + topic)
                mgr.state.created_at -= age
                mgr._save()
            sids[topic] = entry.session_id
        store.close_all_db_handles()

        # The launch scope cannot see a profile session's goal: the bug this test pins.
        with _profile_runtime_scope(home):
            assert GoalManager(sids['22']).state is None

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = config
        runner.session_store = SessionStore(home / 'sessions', config)
        runner._profile_name_for_source = lambda source, adapter_profile=None: source.profile
        runner._delivery_adapter_for = lambda source: SimpleNamespace(_active_sessions={})
        runner._run_in_executor_with_context = asyncio.to_thread
        assert len(runner.session_store.list_sessions()) == 4
        # Hard-deleted while the gateway stays up (startup pruning would have dropped the route).
        dbs[str(home)].sessions.delete(sids['44'], media_root=tmp_path / 'media')
        admitted = []

        async def admit(runner_, adapter, source, prompt):
            admitted.append((source.thread_id, Path(get_hermes_home())))
            return True

        monkeypatch.setattr(run_goal_rekick, '_admit_kick', admit)
        checked = []  # the busy check reads the session's own authority: admissions and viewer registry

        def driven_elsewhere(runner_, sid, chat_id):
            checked.append((sid, Path(get_hermes_home())))
            return False

        monkeypatch.setattr(run_goal_rekick, '_driven_elsewhere', driven_elsewhere)
        # A poller started by the work profile's command must still scan the default profile in its own home.
        with _profile_runtime_scope(named):
            assert await run_goal_rekick.rekick_stalled_goals(runner, now=now) == 2
        assert sorted(admitted) == [('11', home), ('22', named)]
        assert sorted(checked) == sorted([(sids['11'], home), (sids['22'], named), (sids['33'], named),
                                          (sids['44'], home)])

        with _profile_runtime_scope(named):
            idle = GoalManager(sids['33']).state
            assert GoalManager(sids['22']).state.status == 'active'
        assert idle.status == 'paused' and idle.paused_reason.startswith('rekick: idle 25h')
        with _profile_runtime_scope(home):
            gone = GoalManager(sids['44']).state
            assert GoalManager(sids['33']).state is None  # never written into the launch home
        assert gone.status == 'paused' and gone.paused_reason == 'rekick: session ended (no session row)'
    finally:
        store.close_all_db_handles()
        if 'runner' in locals():
            runner.session_store.close_all_db_handles()
        for db in dbs.values():
            db.close()


@pytest.mark.asyncio
async def test_resume_restarts_the_idle_clock(tmp_path, monkeypatch):
    """A goal paused for days and resumed by ``/goal resume`` is driven again, not paused as abandoned."""
    from gateway.run_goal_rekick import MAX_IDLE_SECONDS, _retired_reason

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(goals, '_DB_CACHE', {str(tmp_path): db})
    try:
        mgr = GoalManager('s1')
        mgr.set('ship it')
        mgr.state.created_at -= 3 * MAX_IDLE_SECONDS
        mgr.pause('user-paused')
        t0 = time.time()
        mgr.resume()
        assert GoalManager('s1').state.last_turn_at >= t0
        live = SimpleNamespace(sessions=SimpleNamespace(get=lambda sid: SimpleNamespace(ended_at=None, end_reason=None)))
        store = SimpleNamespace(_is_session_ended_in_db=lambda sid, session_key=None: False,
                                _persistence_for_session_id=lambda sid: live)
        assert _retired_reason(store, 's1', None, GoalManager('s1').state, time.time() + 60) is None
    finally:
        db.close()
