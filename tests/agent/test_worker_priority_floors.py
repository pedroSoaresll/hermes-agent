"""``yield_to_host`` against a stand-in ``/proc`` and recorded priority calls, so the floors and
the fail-open paths are checked even where the test runner has already yielded itself."""
import os

import pytest

from agent import worker_priority
from agent.worker_priority import WORKER_NICE, WORKER_OOM_SCORE_ADJ, yield_to_host

pytestmark = pytest.mark.platforms("linux")
RAISED = [(os.PRIO_PROCESS, 0, WORKER_NICE)] if hasattr(os, 'PRIO_PROCESS') else []


class _Refusing:
    """A ``/proc`` entry the kernel refuses (a file mode cannot refuse a root test runner)."""

    def __init__(self, refused):
        self.refused = refused

    def read_text(self, **_):
        if self.refused == 'read':
            raise PermissionError('read refused')
        return '0'

    def write_text(self, *_, **__):
        raise PermissionError('write refused')


def _install(monkeypatch, score, nice=0):
    asked, calls = [], []
    monkeypatch.setattr(worker_priority, 'Path', lambda path: asked.append(path) or score)
    monkeypatch.setattr(os, 'getpriority', lambda *_: nice)
    monkeypatch.setattr(os, 'setpriority', lambda *args: calls.append(args))
    return asked, calls


@pytest.mark.parametrize('before,nice,after,raised', [
    ('-500\n', 0, str(WORKER_OOM_SCORE_ADJ), True),
    ('1000\n', 15, '1000\n', False),
], ids=['below-the-floors', 'at-or-above'])
def test_floors_raise_and_never_lower(monkeypatch, tmp_path, before, nice, after, raised):
    score = tmp_path / 'oom_score_adj'
    score.write_text(before, encoding='ascii')
    asked, calls = _install(monkeypatch, score, nice)
    yield_to_host()
    assert asked == ['/proc/self/oom_score_adj']
    assert (score.read_text(encoding='ascii'), calls) == (after, RAISED if raised else [])


@pytest.mark.parametrize('content', [None, '', 'garbage\n'], ids=['missing', 'empty', 'garbage'])
def test_an_unusable_proc_entry_is_left_alone_and_niceness_still_applies(monkeypatch, tmp_path, content):
    score = tmp_path / 'oom_score_adj'
    if content is not None:
        score.write_text(content, encoding='ascii')
    _, calls = _install(monkeypatch, score)
    yield_to_host()
    assert (score.read_text(encoding='ascii') if score.exists() else None) == content
    assert calls == RAISED


@pytest.mark.parametrize('refused', ['read', 'write'])
def test_a_refusing_proc_entry_fails_open(monkeypatch, refused):
    _, calls = _install(monkeypatch, _Refusing(refused))
    yield_to_host()
    assert calls == RAISED


def test_a_refused_setpriority_fails_open(monkeypatch, tmp_path):
    score = tmp_path / 'oom_score_adj'
    score.write_text('0', encoding='ascii')
    _install(monkeypatch, score)

    def refuse(*_):
        raise PermissionError('setpriority refused')

    monkeypatch.setattr(os, 'setpriority', refuse)
    yield_to_host()
    assert score.read_text(encoding='ascii') == str(WORKER_OOM_SCORE_ADJ)
