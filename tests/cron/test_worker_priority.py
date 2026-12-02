"""The cron external worker yields to the host on Linux, and what it starts inherits that."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from agent.worker_priority import WORKER_NICE, WORKER_OOM_SCORE_ADJ

ROOT = Path(__file__).resolve().parents[2]
ENV = {**os.environ, 'PYTHONPATH': str(ROOT)}

# The cron external worker's boot step, then a tool-like grandchild reporting what it inherited.
CRON_WORKER = textwrap.dedent('''
    import os, subprocess, sys
    os.nice(int(sys.argv[1]))
    from cron.worker_bootstrap import finish_worker_boot
    finish_worker_boot()
    subprocess.run([sys.executable, '-c', "import os; print(open('/proc/self/oom_score_adj').read().strip(), "
                    "os.nice(0))"], check=True)
''')


@pytest.mark.platforms("linux")
@pytest.mark.parametrize('preset_nice', [0, 15], ids=['raised', 'higher-nice-kept'])
def test_cron_worker_descendants_inherit_the_yield(preset_nice):
    nice = os.nice(0)
    done = subprocess.run([sys.executable, '-c', CRON_WORKER, str(preset_nice)], cwd=ROOT, env=ENV,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [str(WORKER_OOM_SCORE_ADJ), str(max(nice + preset_nice, WORKER_NICE))]
