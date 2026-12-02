"""A link planted where a worker log lives never has its target read, copied, written or chmodded."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_worker_log as kwl

pytestmark = pytest.mark.platforms("posix")

SECRET = b"target secret that must stay where it is\n" * 4
TASK = SimpleNamespace(id="t_link", current_run_id=7)


@pytest.fixture
def log_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    path = kb.worker_log_path(TASK.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def target(tmp_path: Path) -> Path:
    path = tmp_path / "target"
    path.write_bytes(SECRET)
    path.chmod(0o644)
    return path


def _untouched(target: Path) -> None:
    assert (target.read_bytes(), stat.S_IMODE(target.stat().st_mode)) == (SECRET, 0o644)


def _no_copy_in(directory: Path) -> None:
    copies = [p.name for p in directory.iterdir() if not p.is_symlink() and b"target secret" in p.read_bytes()]
    assert copies == []


def _rotate_at(monkeypatch, max_bytes: int) -> None:
    monkeypatch.setattr(kwl, "worker_log_rotation_config", lambda: (max_bytes, 1))


@pytest.mark.parametrize("max_bytes", [16, 1 << 20], ids=["over-rotation-size", "under-rotation-size"])
@pytest.mark.parametrize("run_id", [7, None], ids=["run", "no-run"])
def test_a_link_at_the_log_is_never_followed(log_path, target, monkeypatch, max_bytes, run_id):
    _rotate_at(monkeypatch, max_bytes)
    log_path.symlink_to(target)

    with pytest.raises(OSError):
        kbd._open_worker_log(SimpleNamespace(id=TASK.id, current_run_id=run_id), None)

    _untouched(target)
    _no_copy_in(log_path.parent)
    assert log_path.is_symlink()


def test_a_link_at_the_log_is_refused_without_o_nofollow(log_path, target, monkeypatch):
    monkeypatch.delattr(os, "O_NOFOLLOW")
    log_path.symlink_to(target)
    with pytest.raises(OSError):
        kwl.open_worker_log(log_path)
    _untouched(target)

    log_path.unlink()
    for words in (b"first\n", b"second\n"):
        with kwl.open_worker_log(log_path) as f:
            f.write(words)
    assert log_path.read_bytes() == b"first\nsecond\n"


@pytest.mark.parametrize("has_log", [True, False], ids=["beside-a-log", "alone"])
def test_a_link_left_at_prev_is_never_followed(log_path, target, has_log):
    if has_log:
        log_path.write_bytes(b"earlier run\n")
    log_path.with_name(log_path.name + ".prev").symlink_to(target)

    with kbd._open_worker_log(TASK, None) as f:
        f.write(b"this run\n")

    _untouched(target)
    _no_copy_in(log_path.parent)
    assert (b"earlier run" in log_path.read_bytes()) is has_log


def test_a_link_swapped_in_at_prev_after_the_move_is_never_followed(log_path, target, monkeypatch):
    log_path.write_bytes(b"earlier run\n")
    real_replace = os.replace

    def replace_then_swap(src, dst):
        real_replace(src, dst)
        os.unlink(dst)
        os.symlink(target, dst)

    monkeypatch.setattr(kwl.os, "replace", replace_then_swap)

    with kbd._open_worker_log(TASK, None) as f:
        f.write(b"this run\n")

    _untouched(target)
    _no_copy_in(log_path.parent)


def test_a_link_swapped_in_at_the_log_after_the_open_is_not_chmodded(log_path, target, monkeypatch):
    log_path.write_bytes(b"earlier run\n")
    log_path.chmod(0o664)
    real_open = os.open

    def open_then_swap(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        os.unlink(path)
        os.symlink(target, path)
        return fd

    monkeypatch.setattr(kwl.os, "open", open_then_swap)
    with kwl.open_worker_log(log_path) as f:
        assert stat.S_IMODE(os.fstat(f.fileno()).st_mode) == 0o660

    _untouched(target)


@pytest.mark.parametrize("tail_bytes", [None, 20])
def test_reading_a_linked_log_returns_nothing(log_path, target, tail_bytes):
    log_path.symlink_to(target)
    assert kb.read_worker_log(TASK.id, tail_bytes=tail_bytes) is None


@pytest.mark.parametrize("uid, gid, trusted", [
    pytest.param(100, 999, True, id="own-file"),
    pytest.param(999, 200, True, id="shared-group"),
    pytest.param(300, 999, True, id="owner-of-the-log-folder"),
    pytest.param(999, 400, True, id="group-of-the-log-folder"),
    pytest.param(999, 999, False, id="stranger"),
])
def test_history_is_taken_only_from_an_expected_account(monkeypatch, uid, gid, trusted):
    monkeypatch.setattr(kwl.os, "geteuid", lambda: 100)
    monkeypatch.setattr(kwl.os, "getegid", lambda: 101)
    monkeypatch.setattr(kwl.os, "getgroups", lambda: [200])
    folder = SimpleNamespace(st_uid=300, st_gid=400)
    assert kwl._expected_account(SimpleNamespace(st_uid=uid, st_gid=gid), folder) is trusted


def test_history_of_an_unexpected_account_is_neither_copied_nor_chmodded(log_path, monkeypatch):
    log_path.write_bytes(b"someone else's file\n")
    log_path.chmod(0o664)
    monkeypatch.setattr(kwl, "_expected_account", lambda _info, _folder: False)

    with kbd._open_worker_log(TASK, None) as f:
        f.write(b"this run\n")

    previous = log_path.with_name(log_path.name + ".prev")
    assert b"someone else" not in log_path.read_bytes()
    assert stat.S_IMODE(previous.stat().st_mode) == 0o664
