"""A flush file no session claims is set aside after a week, not warned about at every start."""

import json
import os
import time

from gateway import shutdown_flush
from gateway.shutdown_flush import QUARANTINE_SUFFIX, UNCLAIMED_SPOOL_MAX_AGE_DAYS, _recover_one_payload


def _spool(tmp_path, age_days):
    path = tmp_path / "pending-abc.json"
    payload = {"session_key": "agent:main:webhook:alert:1", "reason": "adapter_shutdown",
               "ts": 1, "data": {"text": "alert text"}}
    path.write_text(json.dumps(payload))
    old = time.time() - age_days * 86400
    os.utime(path, (old, old))
    return path, payload


def test_old_unresolvable_file_is_moved_aside_with_its_text(tmp_path):
    path, payload = _spool(tmp_path, UNCLAIMED_SPOOL_MAX_AGE_DAYS + 1)
    assert _recover_one_payload(None, path, payload, blocked_sessions={}) is False
    assert not path.exists()
    assert "alert text" in path.with_name(path.name + QUARANTINE_SUFFIX).read_text()


def test_recent_unresolvable_file_stays_for_the_next_start(tmp_path):
    path, payload = _spool(tmp_path, 1)
    assert _recover_one_payload(None, path, payload, blocked_sessions={}) is False
    assert path.exists()
    assert not path.with_name(path.name + QUARANTINE_SUFFIX).exists()
