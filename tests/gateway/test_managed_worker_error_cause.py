"""The managed worker says WHY it failed with a fixed token, and the owner books it.

The child's catch-all ``managed_worker_failed`` hid whether a slow host or a code bug ended the
turn. The error frame now carries an optional ``cause`` from a closed set; the owner accepts it
(an unknown value or extra key is still an ``invalid_worker_frame``) and puts it in the card's
``worker_lost`` note. Exception text never crosses the channel.
"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.gateway import test_managed_worker_unknown_status as base

ROOT = Path(__file__).resolve().parents[2]

_RUN_MAIN = """
import sys
import agent.managed_worker as m
from agent.runtime_session_store import WorkerPersistenceError
m.validate_bootstrap = lambda frame: frame
m.read_frame = lambda stream: {}
def host(token):
    exc = WorkerPersistenceError(token)
    exc.host_condition = True  # only WorkerRPC sets it: the owner was too slow, nothing about the card failed
    return exc
def boom(frame, channel, *rest):
    raise eval(sys.argv[1])
m.execute = boom
raise SystemExit(m.main())
"""


def _error_frame_for(exc_source):
    done = subprocess.run([sys.executable, "-c", _RUN_MAIN, exc_source], cwd=ROOT, capture_output=True, timeout=120, check=False)
    frames = [json.loads(line) for line in done.stdout.splitlines() if line.startswith(b"{")]
    assert done.returncode == 1, done.stderr
    return frames[-1]


@pytest.mark.parametrize("exc_source, cause", [
    ("host('worker_receipt_timeout')", "worker_receipt_timeout"),
    ("host('owner_unavailable')", "owner_unavailable"),
    ("host('anything else the rpc says')", "timeout"),
    ("InterruptedError()", "other"),
    ("RuntimeError('sk-secret /home/u/.hermes/token')", "other"),
    ("WorkerPersistenceError('owner said: /var/lib/hermes/secret')", "other"),
    # Not the host's doing: a provider/tool timeout, or an owner message that merely spells a token.
    ("TimeoutError('timed out')", "other"),
    ("TimeoutError('worker_receipt_timeout')", "other"),
    ("WorkerPersistenceError('owner_unavailable')", "other"),
])
def test_the_error_frame_carries_a_fixed_cause_token_and_never_exception_text(exc_source, cause):
    frame = _error_frame_for(exc_source)
    assert frame == {"type": "error", "reason": "managed_worker_failed", "cause": cause}


def _child_sending(frame):
    return base.CHILD.replace("""    out.write(b'{"type": "bogus"}\\n')""",
                              f"""    out.write({(json.dumps(frame) + chr(10)).encode()!r})""")


def _lost_reason_and_cause(tmp_path, monkeypatch, frame):
    from gateway import session_kanban
    from gateway import session_managed_worker as managed
    monkeypatch.setattr(base, "CHILD", _child_sending(frame))
    authority, ref, policy, claim, _published, db = base._authority_with_a_lost_worker(tmp_path, monkeypatch)
    import dataclasses
    policy = dataclasses.replace(policy, kanban_json='{"task_id": "t"}')
    seen = []
    monkeypatch.setattr(session_kanban, "record_worker_loss",
                        lambda policy, reason, **kw: seen.append((reason, kw.get("cause"))))

    async def scenario():
        row = await claim()
        authority.executing[ref.session_id] = row["generation"]
        with pytest.raises(managed.ManagedExecutionUnknown):
            async with asyncio.timeout(30):
                await managed.execute_managed(authority, ref, row, policy)
        await asyncio.gather(*authority._mutation_tasks)
    with db:
        asyncio.run(scenario())
    return seen


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("frame, expected", [
    ({"type": "error", "reason": "managed_worker_failed", "cause": "worker_receipt_timeout"},
     ("managed_worker_failed", "worker_receipt_timeout")),
    ({"type": "error", "reason": "managed_worker_failed"}, ("managed_worker_failed", None)),
    ({"type": "error", "reason": "managed_worker_failed", "cause": "free text"}, ("invalid_worker_frame", None)),
    ({"type": "error", "reason": "managed_worker_failed", "cause": "other", "detail": "x"},
     ("invalid_worker_frame", None)),
])
def test_the_owner_books_the_cause_from_the_error_frame(tmp_path, monkeypatch, frame, expected):
    assert _lost_reason_and_cause(tmp_path, monkeypatch, frame) == [expected]
