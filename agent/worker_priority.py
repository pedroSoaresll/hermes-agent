"""Linux scheduling of a managed worker process: it yields to the gateway and the host beside it.

A worker inherits the gateway unit's ``OOMScoreAdjust``, negative on a host that protects the
gateway, and so would every tool subprocess it starts (test runners, browsers, package managers).
Both values here are inherited by descendants. Linux niceness is per thread, so a worker calls
this from its main thread before it starts any other.
"""
import contextlib
import os
from pathlib import Path

from hermes_platform.host import facts

# The kernel maximum: Kubernetes scores Burstable pods up to 999, so a lower floor would still let
# pods on a shared node be killed before a worker's test runner or browser.
WORKER_OOM_SCORE_ADJ = 1000
WORKER_NICE = 10


def yield_to_host():
    """Raise this process's OOM score and niceness to the worker floors, never lowering either.
    Best effort: a missing /proc or a refused write leaves the inherited value."""
    if facts.os_family() != 'linux':
        return
    with contextlib.suppress(OSError, ValueError):
        score = Path('/proc/self/oom_score_adj')
        if int(score.read_text(encoding='ascii')) < WORKER_OOM_SCORE_ADJ:
            score.write_text(str(WORKER_OOM_SCORE_ADJ), encoding='ascii')
    with contextlib.suppress(OSError):
        if os.getpriority(os.PRIO_PROCESS, 0) < WORKER_NICE:
            os.setpriority(os.PRIO_PROCESS, 0, WORKER_NICE)
