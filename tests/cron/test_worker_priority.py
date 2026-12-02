"""The cron external worker yields to the host on Linux, and what it starts inherits that."""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from agent.worker_priority import WORKER_NICE, WORKER_OOM_SCORE_ADJ
from cron.worker_bootstrap import WORKER_MARKER

ROOT = Path(__file__).resolve().parents[2]
ENV = {**os.environ, 'PYTHONPATH': str(ROOT)}
MAX_NICE = 19  # the kernel clamps here

# The external worker's package import (``-m cron.scheduler`` runs it first), then a tool-like
# grandchild reporting what it inherited.
CRON_WORKER = textwrap.dedent('''
    import os, subprocess, sys
    os.nice(int(sys.argv[1]))
    import pm.environments
    pm.environments.activate_dependencies = lambda root: None
    import cron
    subprocess.run([sys.executable, '-c', "import os; print(open('/proc/self/oom_score_adj').read().strip(), "
                    "os.nice(0))"], check=True)
''')

# Records the order of the dependency boot, the yield and the first lookup of ``cron.jobs``.
ORDER_PROBE = textwrap.dedent('''
    import json, sys
    import pm.environments, agent.worker_priority

    events = []

    class Seen:
        def find_spec(self, name, path=None, target=None):
            if name == 'cron.jobs':
                events.append(name)

    pm.environments.activate_dependencies = lambda root: events.append('boot')
    agent.worker_priority.yield_to_host = lambda: events.append('yield')
    sys.meta_path.insert(0, Seen())
    import cron
    print(json.dumps(events))
''')


def _run(program, *args, marked=True):
    env = {k: v for k, v in ENV.items() if k != WORKER_MARKER}
    if marked:
        env[WORKER_MARKER] = '1'
    done = subprocess.run([sys.executable, '-c', program, *args], cwd=ROOT, env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize('marked,events', [(True, ['boot', 'yield', 'cron.jobs']), (False, ['cron.jobs'])],
                         ids=['external-worker', 'other-importer'])
def test_only_the_marked_worker_yields_and_before_cron_jobs(marked, events):
    assert json.loads(_run(ORDER_PROBE, marked=marked).splitlines()[-1]) == events


@pytest.mark.platforms("linux")
@pytest.mark.parametrize('preset_nice', [0, 15], ids=['raised', 'higher-nice-kept'])
def test_cron_worker_descendants_inherit_the_yield(preset_nice):
    nice = os.nice(0)
    expected_nice = max(min(nice + preset_nice, MAX_NICE), WORKER_NICE)
    assert _run(CRON_WORKER, str(preset_nice)).split() == [str(WORKER_OOM_SCORE_ADJ), str(expected_nice)]
