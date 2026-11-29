import json
import os

import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError


def test_outbox_freezes_failed_payload_and_reopens_exclusively(tmp_path):
    scope = {'session_id': 's', 'execution_id': 'w', 'epoch': 1}
    rows = [{'role': 'user', 'content': 'frozen'}]
    def unavailable(method, **params):
        rows[0]['content'] = 'caller changed'
        raise TimeoutError('offline')
    store = RuntimeSessionStore(unavailable, scope, tmp_path / 'private')
    try:
        with pytest.raises(TimeoutError):
            store.append_messages_batch('s', rows)
        disk = json.loads(store.path.read_text())
        assert disk['pending'][0]['payload']['messages'][0]['content'] == 'frozen'
        assert store.journal['pending'] == disk['pending']
        with pytest.raises(WorkerPersistenceError, match='outbox_in_use'):
            RuntimeSessionStore(unavailable, scope, tmp_path / 'private')
        with pytest.raises(WorkerPersistenceError, match='offline'):
            store.queue_token_counts('s', input_tokens=1)
    finally:
        with pytest.raises(WorkerPersistenceError, match='offline'):
            store.close()
    seen = []
    def commit(method, **params):
        seen.append(params)
        return {'count': 1, 'annotations': [{'_row_id': 42}]}
    restored = RuntimeSessionStore(commit, scope, tmp_path / 'private')
    try:
        assert restored.retry_pending() == []  # reopening already reconciled the acknowledged journal
        assert seen[0]['payload']['messages'][0]['content'] == 'frozen'
        assert json.loads(restored.path.read_text())['pending'] == []
    finally:
        restored.close()


@pytest.mark.platforms('posix')
def test_outbox_has_private_posix_mode(tmp_path):
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    try:
        assert store.path.stat().st_mode & 0o077 == 0
    finally:
        store.close()


def test_outbox_capacity_failure_does_not_advance_or_discard(tmp_path):
    def unavailable(*args, **kwargs):
        raise TimeoutError('offline')
    store = RuntimeSessionStore(unavailable, {'session_id': 's'}, tmp_path / 'private', max_bytes=500)
    try:
        before = store.path.read_bytes()
        with pytest.raises(WorkerPersistenceError, match='outbox_full'):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'x' * 1000}])
        assert store.path.read_bytes() == before
        assert store.failure == 'outbox_full'
    finally:
        with pytest.raises(WorkerPersistenceError, match='outbox_full'):
            store.close()


def test_worker_turn_wait_callbacks_remain_local(tmp_path):
    attempts, notices = [], []
    def rpc(method, **params):
        attempts.append(params)
        return {'value': len(attempts) > 1}
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    try:
        assert store.acquire_session_turn_lease('s', 'holder', wait_seconds=3,
            poll_interval_seconds=.01, on_wait=notices.append)
        assert notices and len(attempts) == 2
        assert all(set(row['payload']) == {'holder', 'ttl_seconds'} for row in attempts)
        assert not store.acquire_session_turn_lease('s', 'holder', should_abort=lambda: True)
    finally:
        store.close()


def test_outbox_filesystem_failure_is_sticky(tmp_path, monkeypatch):
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    def fail_replace(*args):
        raise OSError('disk unavailable')
    monkeypatch.setattr('agent.runtime_session_store.os.replace', fail_replace)
    try:
        with pytest.raises(OSError, match='disk unavailable'):
            store.queue_token_counts('s', input_tokens=1)
        assert store.failure == 'disk unavailable'
    finally:
        store._outbox_owner.close()


def test_outbox_journal_survives_a_cross_device_rename(tmp_path, monkeypatch):
    """The journal publishes through utils.atomic_replace: a bind-mounted outbox whose rename
    fails EXDEV falls back to copy+fsync instead of failing every worker write, and the
    journal stays owner-only (POSIX mode bits; Windows has none to check)."""
    import errno
    import stat
    real_replace = os.replace
    def exdev_replace(src, dst):
        if str(dst).endswith('pending.json'):
            raise OSError(errno.EXDEV, 'cross-device link')
        return real_replace(src, dst)
    monkeypatch.setattr(os, 'replace', exdev_replace)
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    try:
        journal = store.path
        assert json.loads(journal.read_text())['scope'] == {'session_id': 's'}
        if os.name == 'posix':
            assert stat.S_IMODE(journal.stat().st_mode) == 0o600
        assert [p.name for p in journal.parent.iterdir() if p.name.startswith('.pending-')] == []
    finally:
        store._outbox_owner.close()


def test_worker_store_persists_and_restores_the_tools_prefix_pin(tmp_path):
    """persist_agent_tool_names writes the pin through the worker facade and a rebuilt worker
    agent reads it back from the same row (F26). Without the facade method the pin stays NULL
    and a config flip between turns silently forks the cached tools[] prefix."""
    from types import SimpleNamespace
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import session_row
    from tests.fixtures.storage_seed import seed_session
    from tools.mcp_tool_agent import persist_agent_tool_names
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, 'owned', 'cli', system_prompt='prefix')
        epoch = db.runtime.begin_epoch(instance_id='fixture')
        scope = dict(epoch=epoch, execution_id='worker', session_id='owned', generation=0)
        db.worker_executions.register(**scope, kind='compute', adoption_secret='test-secret')
        store = RuntimeSessionStore(lambda method, **p: db.worker_executions.persist_operation(**p), scope,
                                    tmp_path / 'outbox')
        try:
            tools = [{'type': 'function', 'function': {'name': n, 'parameters': {}}}
                     for n in ('terminal', 'tool_search', 'tool_describe', 'tool_call')]
            persist_agent_tool_names(SimpleNamespace(_session_db=store, session_id='owned', tools=tools))
            seed_session(db, 'direct', 'cli', system_prompt='prefix')
            with open_persistence(profile_scope(home=tmp_path)) as persistence:
                persist_agent_tool_names(SimpleNamespace(_session_db=db, persistence=persistence,
                                                         session_id='direct', tools=tools))
            # The same pin the direct store writes (the RPC canonicalizes key order for its receipt
            # digest): a worker-pinned session rebuilt in-process reads back version + tools intact.
            assert (json.loads(session_row(db, 'owned')['tool_names'])
                    == json.loads(session_row(db, 'direct')['tool_names']))
            assert json.loads(store.get_session('owned')['tool_names'])['tools'] == tools
            with pytest.raises(WorkerPersistenceError, match='permission_denied'):
                store.update_session_tool_names('foreign', ['terminal'])
            with pytest.raises(Exception, match='invalid_params'):
                store.update_session_tool_names('owned', [{'not': 'a name'}])
        finally:
            store._outbox_owner.close()
    finally:
        db.close()


def test_one_slow_owner_answer_is_not_fatal_to_the_turn(tmp_path):
    """The owner answering past the receipt budget retries the same journal entry once
    (``worker.persist`` is idempotent by sequence), instead of poisoning the store for the turn."""
    calls = []

    def slow_once(method, **params):
        calls.append(params['sequence'])
        if len(calls) == 1:
            raise TimeoutError('worker_receipt_timeout')
        return {'count': 1, 'annotations': [{'_row_id': 7}]}
    store = RuntimeSessionStore(slow_once, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    try:
        assert store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}]) == 1
        assert calls == [1, 1]  # the same sequence, resent once
        assert store.failure is None and store.journal['pending'] == []
    finally:
        store.close()


def test_a_poisoned_store_recovers_on_the_next_call_when_the_owner_is_back(tmp_path):
    answers = iter([TimeoutError('worker_receipt_timeout'), TimeoutError('worker_receipt_timeout')])

    def flaky(method, **params):
        for answer in answers:
            raise answer
        return {'count': 1, 'annotations': [{'_row_id': 7}]}
    store = RuntimeSessionStore(flaky, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    try:
        with pytest.raises(TimeoutError):  # both attempts of this call were late
            store.append_messages_batch('s', [{'role': 'user', 'content': 'a'}])
        assert store.failure == 'worker_receipt_timeout'
        store.queue_token_counts('s', input_tokens=1)  # the owner is back: the late entry lands first
        assert store.failure is None and store.journal['pending'] == []
    finally:
        store.close()


def test_only_a_receipt_timeout_is_retried(tmp_path):
    calls = []

    def refused(method, **params):
        calls.append(params['sequence'])
        raise WorkerPersistenceError('permission_denied')
    store = RuntimeSessionStore(refused, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    try:
        with pytest.raises(WorkerPersistenceError, match='permission_denied'):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'a'}])
        assert calls == [1]
    finally:
        with pytest.raises(WorkerPersistenceError):
            store.close()


def test_a_bare_timeout_never_leaves_an_empty_failure(tmp_path):
    """``query_identify`` raises ``TimeoutError()`` with no text; ``failure == ''`` read as healthy."""
    def rpc(method, **params):
        raise TimeoutError()
    store = RuntimeSessionStore(rpc, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    try:
        with pytest.raises(TimeoutError):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'a'}])
        assert store.failure == 'TimeoutError'
        with pytest.raises(WorkerPersistenceError, match='TimeoutError'):
            store.queue_token_counts('s', input_tokens=1)  # the cause, not 'pending_receipt'
    finally:
        with pytest.raises(WorkerPersistenceError):
            store.close()


def _worker_rpc_with(monkeypatch, tmp_path, identify, clock=None):
    """A real ``WorkerRPC`` whose discovery says ready and whose identify is ``identify``."""
    from types import SimpleNamespace

    from agent.runtime_session_store import WorkerRPC
    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint',
                        lambda home, timeout: SimpleNamespace(state='ready', endpoint='ep'))
    monkeypatch.setattr('hermes_cli.gateway_runtime.control_home_for', lambda home, endpoint: home)
    monkeypatch.setattr('hermes_cli.gateway_runtime_discovery.query_identify', identify)
    return WorkerRPC(tmp_path)


def test_an_identify_timeout_is_a_retried_host_condition_not_a_charged_failure(tmp_path, monkeypatch):
    from agent.managed_worker import failure_cause
    asked = []

    def identify(home, timeout):
        asked.append(timeout)
        raise TimeoutError()  # what the control socket raises at its deadline
    rpc = _worker_rpc_with(monkeypatch, tmp_path, identify)
    store = RuntimeSessionStore(rpc, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    try:
        with pytest.raises(WorkerPersistenceError, match='owner_unavailable') as caught:
            store.append_messages_batch('s', [{'role': 'user', 'content': 'a'}])
        assert len(asked) == 2  # nothing was sent, so the store tried the same entry once more
        assert store.failure == 'owner_unavailable'
        assert failure_cause(caught.value) == 'owner_unavailable'
    finally:
        with pytest.raises(WorkerPersistenceError):
            store.close()


def test_a_blocked_persist_cannot_outlast_the_stop_window(tmp_path, monkeypatch):
    """A Stop is acknowledged within STOP_ACK_SECONDS (30 s) of the first one, but the agent thread
    that must answer it can be inside the store: both attempts together stay under that window."""
    import agent.runtime_session_store as module
    from gateway.session_managed_worker import STOP_ACK_SECONDS
    now = [1000.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: now[0])
    waited, sent = [], []

    class Link:
        def __init__(self):
            self.reader = type('R', (), {'is_alive': staticmethod(lambda: True)})()
            self.ws = type('W', (), {'close': staticmethod(lambda: None)})()

        def send(self, request_id, message):
            sent.append(request_id)

        def receive(self, timeout):
            waited.append(timeout)
            now[0] += timeout
            raise TimeoutError('worker_receipt_timeout')
    rpc = module.WorkerRPC(tmp_path)
    monkeypatch.setattr(rpc, '_connection', lambda: Link())
    store = RuntimeSessionStore(rpc, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    try:
        with pytest.raises(Exception):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'a'}])
        assert sum(waited) <= module.OWNER_PERSIST_TOTAL_S < STOP_ACK_SECONDS
        assert len(sent) == 2  # a late first answer gets its one retry inside the budget, and no third send
    finally:
        with pytest.raises(Exception):
            store.close()


def _fake_clock_rpc(module, tmp_path, monkeypatch, answers):
    """A real ``WorkerRPC`` over a fake link on a fake clock: ``answers`` is a list of receive outcomes
    (a seconds float = the answer arrives after that long, ``None`` = the wait times out)."""
    now = [1000.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: now[0])
    log = {'waited': [], 'sent': [], 'deadlines': []}

    class Link:
        def __init__(self):
            self.reader = type('R', (), {'is_alive': staticmethod(lambda: True)})()
            self.ws = type('W', (), {'close': staticmethod(lambda: None)})()

        def send(self, request_id, message):
            log['sent'].append(request_id)
            log['deadlines'].append(module._persist_deadline.get())

        def receive(self, timeout):
            log['waited'].append(timeout)
            outcome = answers.pop(0)
            if outcome is None:
                now[0] += timeout
                raise TimeoutError('worker_receipt_timeout')
            now[0] += outcome
            return {'result': {'count': 1, 'annotations': [{'_row_id': 7}]}}
    rpc = module.WorkerRPC(tmp_path)
    monkeypatch.setattr(rpc, '_connection', lambda: Link())
    return rpc, log, now


def test_one_apply_with_recovery_and_a_new_send_shares_one_budget(tmp_path, monkeypatch):
    """A stuck entry resent first, then the new entry: the store lock is held under ONE budget."""
    import agent.runtime_session_store as module
    rpc, log, now = _fake_clock_rpc(module, tmp_path, monkeypatch, [None, None, 20, 20])
    store = RuntimeSessionStore(rpc, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    try:
        with pytest.raises(Exception):  # two late answers: the store is left with a stuck entry
            store.append_messages_batch('s', [{'role': 'user', 'content': 'a'}])
        log['waited'].clear(), log['sent'].clear(), log['deadlines'].clear()
        started = now[0]
        store.append_messages_batch('s', [{'role': 'user', 'content': 'b'}])  # recover entry 1, then send entry 2
        assert len(set(log['deadlines'])) == 1
        assert log['sent'] == [3, 4] or len(log['sent']) == 2
        assert now[0] - started <= module.OWNER_PERSIST_TOTAL_S + 20  # each answer was waited on within the one deadline
        assert max(log['waited']) <= module.OWNER_RECEIPT_TIMEOUT_S
    finally:
        store.close()


def test_a_late_first_answer_is_retried_once_inside_the_budget(tmp_path, monkeypatch):
    import agent.runtime_session_store as module
    rpc, log, _now = _fake_clock_rpc(module, tmp_path, monkeypatch, [None, 3])
    store = RuntimeSessionStore(rpc, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'private')
    try:
        assert store.append_messages_batch('s', [{'role': 'user', 'content': 'a'}]) == 1
        assert len(log['sent']) == 2 and sum(log['waited']) <= module.OWNER_PERSIST_TOTAL_S
    finally:
        store.close()


@pytest.mark.parametrize("slow_step", ["ticket", "connect"])
def test_a_late_redial_cannot_run_past_the_persist_budget(tmp_path, monkeypatch, slow_step):
    """The ticket fetch and the websocket connect each have a fixed 5 s timeout of their own; on a
    redial late in the budget they must take what is LEFT, or one persist outlasts the Stop window."""
    import agent.runtime_session_store as module
    from types import SimpleNamespace
    now = [1000.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: now[0])
    sent = []

    def step(seconds):
        now[0] += seconds

    def discover(home, timeout):
        step(2)
        return SimpleNamespace(state='ready', endpoint='ep')

    def identify(home, timeout):
        step(1)
        return {'pid': -1}

    def ticket(home, endpoint, *, purpose, timeout=5):
        if slow_step == 'ticket':
            step(timeout)  # the control socket stays silent for its whole timeout
            raise TimeoutError()
        return 'tk'

    def connect(url, *, open_timeout, **kw):
        step(open_timeout)
        raise TimeoutError()
    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint', discover)
    monkeypatch.setattr('hermes_cli.gateway_runtime.control_home_for', lambda home, endpoint: home)
    monkeypatch.setattr('hermes_cli.gateway_runtime_discovery.query_identify', identify)
    monkeypatch.setattr('hermes_cli.gateway_client._session_ticket', ticket)
    monkeypatch.setattr('hermes_cli.gateway_client.gateway_ws_target', lambda endpoint, tk: ('ws://x', None))
    monkeypatch.setattr('websockets.sync.client.connect', connect)
    rpc = module.WorkerRPC(tmp_path)
    monkeypatch.setattr(module._OwnerLink, 'send', lambda self, rid, message: sent.append(rid), raising=False)
    start = now[0]
    with module._one_budget():
        now[0] += module.OWNER_PERSIST_TOTAL_S - 6  # a first attempt left 6 s of the budget
        with pytest.raises(WorkerPersistenceError, match='owner_unavailable') as caught:
            rpc('worker.persist', sequence=1)
    assert caught.value.host_condition
    assert now[0] - start <= module.OWNER_PERSIST_TOTAL_S and not sent
