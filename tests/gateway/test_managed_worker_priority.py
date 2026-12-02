"""Managed workers yield to the host on Linux: a raised OOM score and nice 10 that every tool
subprocess inherits, so under pressure an agent's test run goes before the services beside the
gateway (whose unit sets a negative OOMScoreAdjust that its children would otherwise keep)."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from agent import managed_worker
from agent.worker_priority import WORKER_NICE, WORKER_OOM_SCORE_ADJ

ROOT = Path(__file__).resolve().parents[2]
ENV = {**os.environ, 'PYTHONPATH': str(ROOT)}


def _priority(pid):
    return int(Path(f'/proc/{pid}/oom_score_adj').read_text()), os.getpriority(os.PRIO_PROCESS, pid)


@pytest.mark.platforms("linux")
def test_the_managed_worker_yields_and_its_owner_does_not():
    before = _priority(os.getpid())
    worker = subprocess.Popen([sys.executable, '-m', 'agent.managed_worker'], cwd=ROOT, env=ENV,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        assert b'"hello"' in worker.stdout.readline()
        assert _priority(worker.pid) == (WORKER_OOM_SCORE_ADJ, max(before[1], WORKER_NICE))
        assert _priority(os.getpid()) == before
    finally:
        worker.communicate(timeout=60)  # a closed control pipe ends the unbootstrapped worker


def test_the_entry_point_yields_before_it_opens_its_channel(monkeypatch):
    """Holds where the real process above cannot tell: a test runner that has already yielded."""
    events = []

    class Opened(Exception):
        pass

    def channel(stream):
        stream.close()
        events.append('channel')
        raise Opened

    monkeypatch.setattr(managed_worker, 'yield_to_host', lambda: events.append('yield'))
    monkeypatch.setattr(managed_worker, 'WorkerChannel', channel)
    monkeypatch.setattr(sys, 'stdout', sys.__stdout__)
    with pytest.raises(Opened):
        managed_worker.main()
    assert events == ['yield', 'channel']
